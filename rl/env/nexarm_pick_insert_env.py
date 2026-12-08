"""Continuous-action Gymnasium wrapper for the NexArm pick-and-insert task.

This is the PPO-side environment.  It deliberately does **not** overwrite the
original discrete-action environment in ``envs/`` -- that one stays as the
classical baseline.  Here the agent drives the arm with a 6-D continuous
action and must do the whole task itself:

    approach -> grasp -> lift -> carry -> align -> insert -> release

Action (all entries normalised to [-1, 1] before scaling):

    a[0:3]  = (dx, dy, dz)    Cartesian step of the grasp centre  (metres)
    a[3]    = d_yaw           tool yaw increment                  (radians)
    a[4]    = d_pitch         tool pitch increment                (radians)
    a[5]    = grip            -1 fully open .. +1 fully closed

The action is *never* applied by teleporting the robot: it is converted to a
Cartesian target for the damped-least-squares IK, then to joint position
set-points for the MuJoCo actuators, and integrated with ``mj_step``.
"""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

from utils.kinematics import NexArmKinematics
from rl.rewards import InsertionReward, check_success

ROOT = Path(__file__).resolve().parents[2]

# Jaw commands (right, left) -- measured on the Gemini-verified model.
JAW_OPEN = np.array([0.0, 0.0])
JAW_CLOSE = np.array([0.0205, -0.0205])


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "rl_env.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class NexArmPickInsertEnv(gym.Env):
    """Pick-and-insert with a continuous 6-D action space."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 20}

    # ---- physical constants (metres / radians) ---------------------------
    ACTION_XYZ = 0.008      # 卤4 mm per step
    ACTION_YAW = 0.10       # 卤0.10 rad per step
    ACTION_PITCH = 0.12
    GRIP_SLEW = 0.004       # jaw command slew per step (5 steps to close)
    SUBSTEPS = 25           # physics steps per control step
    MOVE_STEPS = 160        # physics steps per Cartesian move
    MOVE_SEGS = 8           # cosine segments within one move
    OBS_CLIP = 5.0

    def __init__(self, config: dict | str | Path | None = None,
                 render_mode: str | None = None,
                 curriculum_stage: int = 4):
        super().__init__()
        self.cfg = config if isinstance(config, dict) else load_config(config)
        self.render_mode = render_mode
        self.curriculum_stage = int(curriculum_stage)

        scene = ROOT / self.cfg["env"]["scene"]
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.kin = NexArmKinematics(self.model, self.data)

        self.tube_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tube")
        self.tube_base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tube_base")
        self.peg_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "peg")
        self.gripper_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper_link")
        self.tube_home = self.model.body_pos[self.tube_bid].copy()

        self.hole_z = float(self.cfg["task"]["hole_z"])
        self.bore_r = float(self.cfg["task"]["bore_radius"])
        self.peg_r = float(self.cfg["task"]["peg_radius"])
        self.max_insert = float(self.cfg["task"]["max_insertion"])
        self.xy_tol = float(self.cfg["success"]["xy_tol"])
        self.tilt_tol = np.deg2rad(float(self.cfg["success"]["tilt_tol_deg"]))
        self.depth_min = float(self.cfg["success"]["depth_min"])
        self.hold_steps = int(self.cfg["success"]["hold_steps"])

        # workspace box for the grasp centre
        pol = self.cfg["polar"]
        self.ACTION_R = float(pol["action_r"])
        self.ACTION_AZ = float(pol["action_az"])
        self.ACTION_ZW = float(pol["action_z"])
        self.AZ_LIMIT = float(pol["az_limit"])
        self.R_LO, self.R_HI = float(pol["r"][0]), float(pol["r"][1])
        self.Z_LO, self.Z_HI = float(pol["z"][0]), float(pol["z"][1])

        self.action_space = spaces.Box(-1.0, 1.0, (6,), dtype=np.float32)
        self.obs_dim = 36
        self.observation_space = spaces.Box(-self.OBS_CLIP, self.OBS_CLIP,
                                            (self.obs_dim,), dtype=np.float32)

        self._rng = np.random.default_rng(int(self.cfg["env"].get("seed", 0)))
        self._target = np.zeros(3)       # grasp-centre target (absolute)
        self._pitch = np.pi / 2
        self._yaw = 0.0
        self._jaw = JAW_OPEN.copy()
        self.episode_steps = 0
        self._hold = 0
        self._stage = 0
        self._prev_dist = 0.0
        self._released = False
        self._renderer = None
        self._viewer = None
        self._info = {}
        self.reward_fn = InsertionReward(self.cfg)

    # ------------------------------------------------------------- helpers
    @property
    def hole_center(self) -> np.ndarray:
        return np.array([self.model.body_pos[self.tube_bid][0],
                         self.model.body_pos[self.tube_bid][1],
                         self.hole_z])

    def current_peg_center(self) -> np.ndarray:
        """World position of the peg body origin (used by tests/monitoring)."""
        return self.data.xpos[self.peg_bid].copy()

    def get_peg_tip(self) -> np.ndarray:
        return self.kin.current_tip()

    def get_hole_center(self) -> np.ndarray:
        return self.hole_center

    def get_alignment_error(self) -> np.ndarray:
        return (self.hole_center - self.kin.current_tip())[:2]

    def _tilt(self) -> float:
        axis = self.kin.tool_axis()
        return float(np.arccos(np.clip(abs(axis[2]), -1.0, 1.0)))

    def _depth(self) -> float:
        tip = self.kin.current_tip()
        hole = self.hole_center
        err_xy = float(np.linalg.norm((hole - tip)[:2]))
        clearance = self.bore_r - self.peg_r + 0.001
        if err_xy > clearance:
            return 0.0
        return float(np.clip(hole[2] - tip[2], 0.0, self.max_insert))

    def _max_contact_force(self) -> float:
        if self.data.ncon == 0:
            return 0.0
        f = np.zeros(6)
        best = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            n1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
            n2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
            if "jaw_pad" in n1 or "jaw_pad" in n2:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, f)
            best = max(best, abs(float(f[0])))
        return best


    # --------------------------------------------------- real contact checks
    def _contact_flags(self):
        """Left/right jaw pad contact with the peg collider + table support."""
        if not hasattr(self, "_gid"):
            self._gid = {
                "right": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_jaw_pad"),
                "left": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_jaw_pad"),
                "peg": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "peg_coll"),
                "table": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top"),
            }
        g = self._gid
        right = left = on_table = False
        n = 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = (c.geom1, c.geom2)
            if g["peg"] in pair:
                if g["right"] in pair:
                    right = True; n += 1
                if g["left"] in pair:
                    left = True; n += 1
                if g["table"] in pair:
                    on_table = True
        return left, right, on_table, n

    def _peg_state(self):
        pos = self.data.xpos[self.peg_bid].copy()
        mat = self.data.xmat[self.peg_bid].reshape(3, 3)
        return pos, mat

    def _obs(self) -> np.ndarray:
        """Rotation-invariant observation in the arm's local cylindrical frame.

        NexArm is symmetric about its base yaw axis, so absolute world XY
        would force the network to learn the same behaviour 200 degrees apart.
        Every horizontal quantity below is expressed as (r, az) relative to the
        tool, which makes any bearing in the 220-degree sector equivalent.
        """
        q = self.data.qpos[:5]
        qd = self.data.qvel[:5]
        jaw = float(self._jaw[0] - self._jaw[1])        # 0 open .. 0.041 closed
        gc, _ = self.kin.fk_grasp(q)
        peg_pos, peg_mat = self._peg_state()
        peg_axis = peg_mat[:, 2]
        hole = self.hole_center
        tip = self.kin.current_tip()
        err = float(np.linalg.norm((hole - tip)[:2]))
        depth = self._depth()
        force = self._max_contact_force()
        pg = self.data.site_xpos[self.model.site("peg_grasp").id].copy()
        l_c, r_c, on_table, _n = self._contact_flags()

        def cyl(p, origin):
            r = float(np.hypot(p[0], p[1]))
            az = float(np.arctan2(p[1], p[0]))
            r0 = float(np.hypot(origin[0], origin[1]))
            az0 = float(np.arctan2(origin[1], origin[0]))
            return r, az, r0, az0

        r_gc = float(np.hypot(gc[0], gc[1]))
        az_gc = float(np.arctan2(gc[1], gc[0]))
        r_pg, az_pg = float(np.hypot(pg[0], pg[1])), float(np.arctan2(pg[1], pg[0]))
        r_tp, az_tp = float(np.hypot(tip[0], tip[1])), float(np.arctan2(tip[1], tip[0]))
        r_hl, az_hl = float(np.hypot(hole[0], hole[1])), float(np.arctan2(hole[1], hole[0]))
        # the scalar tan_* are fine-grained tangential errors (arc length / 30mm)
        obs = np.concatenate([
            q / 2.09,                                             # 5
            np.clip(qd / 4.0, -2, 2),                             # 5
            [jaw / 0.041, self._pitch / 1.5707963],               # 2
            [r_gc / 0.35, az_gc / 2.09, gc[2] / 0.25],            # 3
            [(r_pg - r_gc) / 0.05, (az_pg - az_gc) / 0.5,
             (pg[2] - gc[2]) / 0.05,
             np.clip(r_gc * (az_pg - az_gc) / 0.03, -3, 3)],      # 4  grasp offset
            [(r_hl - r_tp) / 0.05, (az_hl - az_tp) / 0.5,
             (hole[2] - tip[2]) / 0.05,
             np.clip(r_tp * (az_hl - az_tp) / 0.03, -3, 3)],      # 4  hole offset
            [peg_pos[2] / 0.20, err / 0.05, depth / 0.07,
             self._tilt() / 0.35, force / 40.0],                  # 5  rod state
            [float(l_c), float(r_c), float(on_table)],            # 3  contact
            [float(self._grasped), float(self._lifted),
             float(self._carried), float(self._inserted),
             float(self._released)],                              # 5  stage flags
        ]).astype(np.float32)
        return np.clip(obs, -self.OBS_CLIP, self.OBS_CLIP)

    def _apply_action(self, action: np.ndarray):
        # stages 1-2 only need translation + gripper; freezing yaw/pitch keeps
        # the exploration space small enough for PPO to find the grasp.
        if self.curriculum_stage <= 2:
            action = np.array(action, dtype=float).copy()
            action[3] = 0.0
            action[4] = 0.0
        """Decode the normalised action into a Cartesian IK target + jaw command."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)

        gc_now, _ = self.kin.fk_grasp(self.data.qpos[:5])
        r_now = float(np.hypot(gc_now[0], gc_now[1]))
        az_now = float(np.arctan2(gc_now[1], gc_now[0]))
        r_tgt = float(np.clip(r_now + a[0] * self.ACTION_R, self.R_LO, self.R_HI))
        az_tgt = float(np.clip(az_now + a[1] * self.ACTION_AZ,
                               -self.AZ_LIMIT, self.AZ_LIMIT))
        z_tgt = float(np.clip(gc_now[2] + a[2] * self.ACTION_ZW, self.Z_LO, self.Z_HI))
        self._target = np.array([r_tgt * np.cos(az_tgt),
                                 r_tgt * np.sin(az_tgt), z_tgt])
        self._yaw += a[3] * self.ACTION_YAW
        # the wrist cannot exceed q4 = +-2.09, and q4 = pitch - (q2+q3), so a
        # commanded pitch above pi/2 would silently clamp and the tool would
        # never reach horizontal (that is what broke the 240-degree expert)
        self._pitch = float(np.clip(self._pitch + a[4] * self.ACTION_PITCH,
                                    np.deg2rad(-90.0), 0.5 * np.pi))

        # gripper: a[5] = -1 open, +1 closed, 0 holds the current aperture
        # (the old `a[5] < 0 else JAW_CLOSE` made a neutral action slam the
        # jaws shut, which destroyed the approach)
        if a[5] < -0.1:
            want = JAW_OPEN
        elif a[5] > 0.1:
            want = JAW_CLOSE
        else:
            want = self._jaw.copy()
        goal = self._jaw + np.clip(want - self._jaw, -self.GRIP_SLEW, self.GRIP_SLEW)
        self._jaw = goal

        # Solve the IK from the *measured* joint state (never from the stale
        # ctrl) and drive the actuators straight to that set-point, mirroring
        # the verified discrete environment.  An earlier version first solved
        # from data.ctrl and reset _target to the current pose whenever that
        # stale seed failed, which silently froze the arm in place.
        p_start, _ = self.kin.fk_grasp(self.data.qpos[:5])
        q_now = self.data.qpos[:5].copy()
        res = self.kin.solve_grasp_center(self._target, q_now,
                                          pitch=self._pitch, iters=80)
        if not (res.converged and res.pos_err <= 0.02):
            # horizontal grasps need a large q2, otherwise q4 = pitch-(q2+q3)
            # exceeds its +-2.09 limit and the IK reports "unreachable"
            seed = np.array([q_now[0], 0.65, -0.85, 0.0, 0.0])
            res2 = self.kin.solve_grasp_center(self._target, seed,
                                               pitch=self._pitch, iters=120)
            if res2.converged and res2.pos_err <= 0.02:
                res = res2
        q4_raw = self._pitch - (res.q[1] + res.q[2])
        if res.converged and abs(q4_raw) > 2.05:
            # the IK found a branch where the wrist would have to exceed its
            # limit; re-solve from a large-q2 seed that keeps q4 inside range
            seed = np.array([q_now[0], 0.75, -0.90, 0.0, 0.0])
            res3 = self.kin.solve_grasp_center(self._target, seed,
                                               pitch=self._pitch, iters=150)
            if res3.converged and abs(self._pitch - (res3.q[1] + res3.q[2])) <= 2.05:
                res = res3
        ok = bool(res.converged and res.pos_err <= 0.02
                  and abs(res.q[1]) <= 2.05 and abs(res.q[2]) <= 2.05)
        if ok:
            # solve_grasp_center only returns q1..q3; q4 keeps the tool pitch
            q_cmd = np.zeros(5)
            q_cmd[:3] = np.clip(res.q[:3], -2.09, 2.09)
            q_cmd[3] = float(np.clip(self._pitch - (res.q[1] + res.q[2]), -2.09, 2.09))
            q_cmd[4] = float(np.clip(self._yaw, -2.09, 2.09))
            self.data.ctrl[:5] = q_cmd
        else:
            self._target = p_start.copy()
            self.data.ctrl[:5] = q_now
        self.data.ctrl[5] = 0.0
        self.data.ctrl[6:8] = self._jaw
        for _ in range(self.SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        return ok


    def _move_cartesian(self, p0, p1, jaw_cmd, pitch0=0.0, pitch1=0.0,
                        steps=160, n_seg=16):
        """Cosine-interpolated Cartesian move through IK set-points."""
        q_cur = self.data.ctrl[:5].copy()
        sps = max(1, steps // n_seg)
        for k in range(1, n_seg + 1):
            s = 0.5 * (1.0 - np.cos(np.pi * k / n_seg))
            p = (1.0 - s) * p0 + s * p1
            pitch = (1.0 - s) * pitch0 + s * pitch1
            q_next = self.kin.solve_grasp_center(p, q_cur, pitch=pitch, iters=90).q
            for i in range(1, sps + 1):
                a = i / sps
                self.data.ctrl[:5] = (1.0 - a) * q_cur + a * q_next
                self.data.ctrl[5] = 0.0
                self.data.ctrl[6:8] = jaw_cmd
                mujoco.mj_step(self.model, self.data)
            q_cur = q_next

    def _scripted_grasp_and_hover(self, rng):
        """Teleport the arm to the grasp pose (exactly like the verified
        discrete env), close the jaws on the lying peg, then lift/pitch/hover."""
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        tj = float(self.cfg["randomization"]["tube_xy_jitter"])
        tube_xy = self.tube_home[:2] + rng.uniform(-tj, tj, size=2)
        self.model.body_pos[self.tube_bid][:2] = tube_xy
        self.model.body_pos[self.tube_base_bid][:2] = tube_xy
        mujoco.mj_forward(self.model, self.data)

        peg_grasp_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "peg_grasp")
        pg0 = self.data.site_xpos[peg_grasp_sid].copy()
        p_grasp = np.array([pg0[0], pg0[1], 0.017])
        q_grasp = self.kin.solve_grasp_center(
            p_grasp, np.array([0.0, 0.65, -0.85, 1.77, 0.0]),
            pitch=np.pi / 2, iters=120).q
        self.data.qpos[:5] = q_grasp
        self.data.qpos[5] = 0.0
        self.data.qpos[6:8] = JAW_OPEN
        self.data.qvel[:] = 0.0
        self.data.ctrl[:5] = q_grasp
        self.data.ctrl[5] = 0.0
        self.data.ctrl[6:8] = JAW_OPEN
        mujoco.mj_forward(self.model, self.data)

        for i in range(1, 181):
            f = 0.5 * (1.0 - np.cos(np.pi * i / 180))
            self.data.ctrl[6:8] = f * JAW_CLOSE
            mujoco.mj_step(self.model, self.data)
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)

        hole = self.hole_center
        pj = float(self.cfg["randomization"]["peg_xy_jitter"])
        zj = float(self.cfg["randomization"]["peg_z_jitter"])
        px, py = rng.uniform(-pj, pj, size=2)
        pz = float(hole[2] + self.cfg["randomization"]["peg_z_hover"] + rng.uniform(-zj, zj))
        hole_az = float(np.arctan2(hole[1] + py, hole[0] + px))
        u_hole = np.array([np.cos(hole_az), np.sin(hole_az)])
        grasp_xy_target = np.array([hole[0] + px, hole[1] + py]) - 0.007 * u_hole

        p_lift = np.array([pg0[0], pg0[1], 0.155])
        gh = 0.082 if not hasattr(self, "_grasp_h") else self._grasp_h
        p_hover_grasp = np.array([grasp_xy_target[0], grasp_xy_target[1], pz + gh])
        self._move_cartesian(p_grasp, p_lift, JAW_CLOSE, pitch0=np.pi / 2, pitch1=np.pi / 2,
                             steps=200, n_seg=18)
        self._move_cartesian(p_lift, p_hover_grasp, JAW_CLOSE, pitch0=np.pi / 2, pitch1=0.0,
                             steps=340, n_seg=30)
        for _ in range(int(self.cfg["episode"]["settle_steps"])):
            mujoco.mj_step(self.model, self.data)
        self._grasp_h = float(self.kin.current_grasp_center()[2] - self.kin.current_tip()[2])
        self._target = self.kin.current_grasp_center().copy()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        rng = self._rng
        cfg = self.cfg
        opts = dict(options or {})

        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        # ---- full 220-degree sector sampling (stage 4) --------------------
        if self.curriculum_stage >= 4:
            jit = cfg["randomization"]
            grasp_sid = self.model.site("peg_grasp").id
            for _try in range(200):
                r_p = rng.uniform(*jit["peg_r"])
                az_p = rng.uniform(*jit["peg_az"])
                r_t = rng.uniform(*jit["tube_r"])
                az_t = rng.uniform(*jit["tube_az"])
                peg_xy = np.array([r_p * np.cos(az_p), r_p * np.sin(az_p)])
                tube_xy = np.array([r_t * np.cos(az_t), r_t * np.sin(az_t)])
                if np.linalg.norm(peg_xy - tube_xy) < float(jit["min_centre_gap"]):
                    continue
                self.model.body_pos[self.tube_bid][:2] = tube_xy
                self.model.body_pos[self.tube_base_bid][:2] = tube_xy
                peg0 = np.array([peg_xy[0], peg_xy[1], 0.0102])
                peg_quat = np.array([
                    np.cos(az_p / 2) * np.cos(np.pi / 4),
                    -np.sin(az_p / 2) * np.sin(np.pi / 4),
                    np.cos(az_p / 2) * np.sin(np.pi / 4),
                    np.sin(az_p / 2) * np.cos(np.pi / 4),
                ])
                peg_qadr = self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "peg_free")]
                self.data.qpos[peg_qadr:peg_qadr + 3] = peg0
                self.data.qpos[peg_qadr + 3:peg_qadr + 7] = peg_quat
                mujoco.mj_forward(self.model, self.data)
                gap_g = np.linalg.norm(self.data.site_xpos[grasp_sid][:2] - tube_xy)
                if gap_g >= float(jit["min_grasp_gap"]):
                    break
            # neutral home: az=0, r=0.22, z=0.165, tool straight down, jaws open
            home = self.cfg["home"]
            q0 = self.kin.solve_grasp_center(
                np.array([home["r"], 0.0, home["z"]]),
                np.array([0.0, 0.30, -0.45, 0.15, 0.0]), pitch=0.0, iters=150).q
            self.data.qpos[:5] = q0
            self.data.qpos[5] = 0.0
            self.data.qpos[6:8] = JAW_OPEN
            self._pitch = 0.0
        else:
            # randomised tube position
            tj = float(opts.get("tube_jitter", cfg["randomization"]["tube_xy_jitter"]))
            tube_xy = self.tube_home[:2] + rng.uniform(-tj, tj, 2)
            self.model.body_pos[self.tube_bid][:2] = tube_xy
            self.model.body_pos[self.tube_base_bid][:2] = tube_xy

            # randomised lying peg pose on the bench
            pj = float(opts.get("peg_jitter", cfg["randomization"]["peg_xy_jitter"]))
            peg0 = np.array([0.1663, -0.0811, 0.0102]) + np.array([rng.uniform(-pj, pj),
                                                                   rng.uniform(-pj, pj), 0.0])
            # The rod must lie along the arm's radial direction: with only five
            # actuated axes the tool cannot yaw about z, so a rod lying across that
            # direction would reach the hole 20-25 deg off vertical.  Read the
            # allowed yaw jitter from the config (0.0 = strictly radial) and lay
            # the rod down as R_z(az) @ R_y(pi/2) with az the actual radial bearing.
            yaw_r = float(opts.get("peg_yaw",
                                   cfg["randomization"].get("peg_yaw", 0.0)))
            az = float(np.arctan2(peg0[1], peg0[0]) + rng.uniform(-yaw_r, yaw_r))
            peg_quat = np.array([
                np.cos(az / 2) * np.cos(np.pi / 4),
                -np.sin(az / 2) * np.sin(np.pi / 4),
                np.cos(az / 2) * np.sin(np.pi / 4),
                np.sin(az / 2) * np.cos(np.pi / 4),
            ])

            peg_qadr = self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "peg_free")]
            self.data.qpos[peg_qadr:peg_qadr + 3] = peg0
            self.data.qpos[peg_qadr + 3:peg_qadr + 7] = peg_quat

            mujoco.mj_forward(self.model, self.data)

            # arm start pose depends on the curriculum stage
            stage = self.curriculum_stage
            if stage <= 1:
                # stage 1: start from the home pose, far from the peg
                q0 = np.array([0.0, 0.65, -0.85, 1.77, 0.0])
                self.data.qpos[:5] = q0
                self.data.qpos[5] = 0.0
                self.data.qpos[6:8] = JAW_OPEN
            elif stage == 2:
                # stage 2: start already hovering above the lying peg
                grasp_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "peg_grasp")
                pg = self.data.site_xpos[grasp_sid].copy()
                hover = np.array([pg[0], pg[1], 0.055])
                q0 = self.kin.solve_grasp_center(hover, np.array([0.0, 0.65, -0.85, 1.77, 0.0]),
                                                 pitch=np.pi / 2, iters=120).q
                self.data.qpos[:5] = q0
                self.data.qpos[5] = 0.0
                self.data.qpos[6:8] = JAW_OPEN
            else:
                # stages 3-4: END-TO-END.  The policy must learn the grasp itself,
                # so we only place the tool above the lying peg and let it work.
                # (the old scripted pick-up is intentionally NOT called here)
                grasp_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "peg_grasp")
                pg = self.data.site_xpos[grasp_sid].copy()
                jitter = 0.010 if stage == 3 else 0.025
                hover = np.array([pg[0] + rng.uniform(-jitter, jitter),
                                  pg[1] + rng.uniform(-jitter, jitter), 0.060])
                q0 = self.kin.solve_grasp_center(hover, np.array([0.0, 0.65, -0.85, 1.77, 0.0]),
                                                 pitch=np.pi / 2, iters=120).q
                self.data.qpos[:5] = q0
                self.data.qpos[5] = 0.0
                self.data.qpos[6:8] = JAW_OPEN


        if True:
            self.data.qvel[:] = 0.0
            self.data.ctrl[:5] = self.data.qpos[:5]
            self.data.ctrl[5] = 0.0
            self.data.ctrl[6:8] = JAW_OPEN
            for _ in range(60):
                mujoco.mj_step(self.model, self.data)

        gc, _ = self.kin.fk_grasp(self.data.qpos[:5])
        self._target = gc.copy()
        # NOTE: in this kinematics module pitch=0 means the tool points straight
        # down (q2+q3+q4=0); pitch=pi/2 is the horizontal grasp.  The scripted
        # pick-up finishes with the peg upright, i.e. pitch=0.
        # stage 1 starts from the upright home pose; stages 2-4 start hovering
        # above the lying peg with a horizontal tool, so pitch = pi/2.
        # stage 4 starts from the neutral HOME pose with a vertical tool
        self._pitch = 0.0 if (self.curriculum_stage <= 1 or self.curriculum_stage >= 4) else np.pi / 2
        self._yaw = 0.0
        self._jaw = JAW_OPEN.copy()
        self.episode_steps = 0
        self._hold = 0
        self._stage = 0
        self._released = False
        self._grasped = False
        self._lifted = False
        self._carried = False
        self._inserted = False
        self._prev_dist = float(np.linalg.norm(self.get_alignment_error()))
        self._info = {}
        self.reward_fn.reset()
        return self._obs(), {"stage": self._stage}

    # ------------------------------------------------------------- step
    def step(self, action):
        reachable = self._apply_action(action)
        self.episode_steps += 1

        tip = self.kin.current_tip()
        hole = self.hole_center
        err = float(np.linalg.norm((hole - tip)[:2]))
        depth = self._depth()
        tilt = self._tilt()
        force = self._max_contact_force()

        # ---- staged success bookkeeping (mirrors the curriculum) --------
        peg_pos, peg_mat = self._peg_state()
        peg_axis = peg_mat[:, 2]
        lifted = float(peg_pos[2]) > 0.045
        if self._stage == 0 and lifted:
            self._stage = 1
        if self._stage == 1 and err < 0.02:
            self._stage = 2
        if self._stage == 2 and depth > self.depth_min:
            self._stage = 3

        aligned = err < self.xy_tol and tilt < self.tilt_tol
        inside = depth >= self.depth_min
        # released = jaws opened while the peg is inside the tube
        released = inside and self._jaw[0] < 0.005 and self._jaw[1] > -0.005

        jaw_closed = bool(abs(self._jaw[0] - self._jaw[1]) > 0.030)
        gc_now, _ = self.kin.fk_grasp(self.data.qpos[:5])
        gs = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "peg_grasp")
        d_vec = peg_pos - gc_now
        dist_peg = float(np.linalg.norm(d_vec))
        dist_lat = float(np.linalg.norm(d_vec[:2]))
        dist_vert = float(abs(d_vec[2]))
        gc_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "peg_grasp")
        peg_grasp_p = self.data.site_xpos[gc_sid].copy()
        l_c, r_c, on_table, n_jaw = self._contact_flags()
        # A horizontal grasp puts the tool centre ~20 mm above peg_grasp, so
        # the tolerance must cover that fixed offset plus some slack.
        grasped = bool(jaw_closed and l_c and r_c and
                       np.linalg.norm(peg_grasp_p - gc_now) < 0.022)
        inserted = bool(depth >= self.depth_min)

        # ---- latch the six task milestones (order matters) --------------
        # grasp: closed jaw AND the peg is actually between the fingers
        self._grasped = self._grasped or grasped
        # lift: peg rises off the bench *after* being grasped
        self._lifted = self._lifted or (self._grasped and lifted)
        # carry: peg moved near the hole while still held
        self._carried = self._carried or (
            self._lifted and grasped and err < 0.030)
        # insert: real depth reached while holding the peg over the hole
        self._inserted = self._inserted or (
            self._carried and depth >= self.depth_min)
        # release: jaws open while the peg is inside the hole
        self._released = self._released or (self._inserted and released)

        if self._inserted and aligned and self._jaw[0] < 0.005:
            # count the hold on "jaws open" rather than the per-step
            # `released` flag: `inside` flickers once the rod settles deeper
            # than the tip-based test expects, which reset the counter.
            self._hold += 1
        else:
            self._hold = 0

        success = bool(self._is_task_success(err, depth, tilt, force)
                       and self._hold >= self.hold_steps)

        reward, parts = self.reward_fn(
            err_xy=err, depth=depth, tilt=tilt, force=force, reachable=reachable,
            dist_peg=dist_peg, dist_lat=dist_lat, dist_vert=dist_vert,
            # stage must follow the *actual* physical progress, not the
            # curriculum index: otherwise end-to-end training at stage 4 was
            # handed "insert" from the very first step and lost all approach
            # and grasp shaping.
            phase=("grasp" if not self._lifted else "insert"),
            lifted=lifted, grasped=grasped, inserted=inserted,
            success=success, jaw_closed=jaw_closed,
            peg_z=float(peg_pos[2]), released=bool(released))
        self._reward_parts = parts
        terminated = success
        truncated = self.episode_steps >= int(self.cfg["episode"]["max_steps"])

        self._prev_dist = err
        info = {
            "success": success,
            "stage": self._stage,
            "err_xy": err,
            "depth": depth,
            "tilt_deg": float(np.rad2deg(tilt)),
            "contact_force": force,
            "reachable": reachable,
            "is_success": success,
            "grasped": bool(self._grasped),
            "lifted": bool(self._lifted),
            "carried": bool(self._carried),
            "inserted": bool(self._inserted),
            "released": bool(self._released),
            "n_jaw_contacts": int(n_jaw),
            "jaw_left_contact": bool(l_c),
            "jaw_right_contact": bool(r_c),
            "on_table": bool(on_table),
            "grasped_now": bool(grasped),
            "dist_peg_grasp": float(float(np.linalg.norm(peg_grasp_p - gc_now))),
            "reward_parts": getattr(self, "_reward_parts", {}),
        }
        self._info = info
        return self._obs(), float(reward), terminated, truncated, info

    # -------------------------------------------------------------- success
    def _is_task_success(self, err_xy: float, depth: float,
                         tilt: float, force: float) -> bool:
        """Full-task success: all six milestones must have happened."""
        return bool(
            self._grasped and self._lifted and self._carried
            and self._inserted and self._released
            and err_xy < self.xy_tol and tilt < self.tilt_tol
            and depth >= self.depth_min
            and force < float(self.cfg["reward"]["force_max"]))

    # ------------------------------------------------------------- reward
    def _reward(self, err, depth, tilt, force, success, reachable,
                dist_peg: float = 1.0) -> float:
        w = self.cfg["reward"]
        r = 0.0
        # stages 1-2 are about reaching / grasping the rod on the bench:
        # reward getting the finger centre onto the rod, NOT the hole.
        if self.curriculum_stage <= 2:
            r += float(w.get("w_approach", 1.5)) * float(
                np.exp(-(dist_peg / float(w.get("approach_scale", 0.030))) ** 2))
            r += w["w_tilt"] * float(np.exp(-(tilt / w["tilt_scale"]) ** 2))
            if force > w["force_free"]:
                r -= w["w_force"] * (force - w["force_free"])
            if not reachable:
                r -= w["w_unreachable"]
            r -= w["w_step"]
            return r
        # dense alignment shaping
        r += w["w_align"] * float(np.exp(-(err / w["align_scale"]) ** 2))
        r += w["w_tilt"] * float(np.exp(-(tilt / w["tilt_scale"]) ** 2))
        # progress along z inside the bore
        r += w["w_depth"] * min(depth / w["depth_scale"], 1.0)
        # penalties
        if force > w["force_free"]:
            r -= w["w_force"] * (force - w["force_free"])
        if not reachable:
            r -= w["w_unreachable"]
        r -= w["w_step"]
        if success:
            r += w["w_success"]
        return float(r)

    # ------------------------------------------------------------- render
    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "overview")
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product, w-x-y-z convention (matches MuJoCo)."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])
