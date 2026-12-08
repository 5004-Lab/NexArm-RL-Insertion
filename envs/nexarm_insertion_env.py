"""Gymnasium environment: NexArm peg-in-hole insertion with pure-physics grasp.

The 20 mm x 100 mm peg is a free rigid body (<freejoint/>) standing on the
workbench under gravity (-9.81 m/s^2) with full 6-D contact friction (condim=6,
elliptic friction cone, noslip solver) — ZERO weld constraint.

During reset(), the arm physically approaches the free-standing peg on the
table, closes its parallel jaws onto the peg with real friction clamping, lifts
it off the table, and carries it to a randomized hover pose above the hollow
tube.  During step(), the agent controls 6 discrete Cartesian moves (+/-X, +/-Y,
+/-Z) via MuJoCo position actuators and mj_step to align and insert the peg.
"""
from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import yaml
from gymnasium import spaces

from utils.kinematics import DEFAULT_GRASP_HEIGHT_ON_PEG, NexArmKinematics

ROOT = Path(__file__).resolve().parents[1]

ACTIONS = np.array([
    [1.0, 0.0, 0.0],    # 0  +X
    [-1.0, 0.0, 0.0],   # 1  -X
    [0.0, 1.0, 0.0],    # 2  +Y
    [0.0, -1.0, 0.0],   # 3  -Y
    [0.0, 0.0, 1.0],    # 4  +Z  (up)
    [0.0, 0.0, -1.0],   # 5  -Z  (down)
])
ACTION_NAMES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]

JAW_OPEN = np.array([0.0, 0.0])
JAW_CLOSE = np.array([0.0205, -0.0205])


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "env.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class NexArmPegInsertionEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 20}

    def __init__(self, config: dict | str | Path | None = None, render_mode: str | None = None):
        super().__init__()
        cfg = config if isinstance(config, dict) else load_config(config)
        self.cfg = cfg
        self.render_mode = render_mode

        scene = ROOT / cfg["env"]["scene"]
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.kin = NexArmKinematics(self.model, self.data)

        self.tube_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tube")
        self.tube_base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tube_base")
        self.peg_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "peg")
        self.gripper_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper_link")
        self.tube_home = self.model.body_pos[self.tube_bid].copy()

        self.obs_dim = 16
        clip = float(cfg.get("observation", {}).get("clip", 5.0))
        self._obs_clip = clip
        self.observation_space = spaces.Box(-clip, clip, (self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(6)

        self.episode_steps = 0
        self._success_hold = 0
        self._prev_dist = 0.0
        self._grasp_z_offset = DEFAULT_GRASP_HEIGHT_ON_PEG
        self._rng = np.random.default_rng(cfg["env"].get("seed", 0))
        self._viewer = None
        self._renderer = None

    # ------------------------------------------------------- helper accessors
    @property
    def hole_center(self) -> np.ndarray:
        return np.array([
            self.model.body_pos[self.tube_bid][0],
            self.model.body_pos[self.tube_bid][1],
            float(self.cfg["task"]["hole_z"]),
        ])

    def get_peg_tip(self) -> np.ndarray:
        return self.kin.current_tip()

    def get_hole_center(self) -> np.ndarray:
        return self.hole_center

    def get_alignment_error(self) -> np.ndarray:
        return (self.hole_center - self.kin.current_tip())[:2]

    def _max_contact_force(self) -> float:
        if self.data.ncon == 0:
            return 0.0
        f = np.zeros(6)
        best = 0.0
        for i in range(self.data.ncon):
            # Exclude normal clamping contacts between jaws and peg when scoring tube collision
            c = self.data.contact[i]
            n1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
            n2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
            if "jaw_pad" in n1 or "jaw_pad" in n2:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, f)
            best = max(best, abs(f[0]))
        return float(best)

    def _tilt(self) -> float:
        axis = self.kin.tool_axis()
        return float(np.arccos(np.clip(axis[2], -1.0, 1.0)))

    def _depth(self) -> float:
        tip = self.kin.current_tip()
        hole = self.hole_center
        err_xy = float(np.linalg.norm((hole - tip)[:2]))
        clearance = float(self.cfg["task"]["bore_radius"] - self.cfg["task"]["peg_radius"]) + 0.001
        if err_xy > clearance:
            return 0.0
        return float(np.clip(hole[2] - tip[2], 0.0, self.cfg["task"]["max_insertion"]))

    def _move_cartesian(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        jaw_cmd: np.ndarray,
        pitch0: float = 0.0,
        pitch1: float = 0.0,
        steps: int = 160,
        n_seg: int = 16,
    ):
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

    # ------------------------------------------------------------------ spaces
    def _obs(self) -> np.ndarray:
        q = self.data.qpos[:4]
        qd = self.data.qvel[:4]
        tip = self.kin.current_tip()
        hole = self.hole_center
        rel = hole - tip
        err_xy = float(np.linalg.norm(rel[:2]))
        depth = self._depth()
        tilt = self._tilt()
        force = self._max_contact_force()
        touched = 1.0 if force > 0.1 else 0.0
        obs = np.concatenate([
            q / 2.09,
            qd / 4.0,
            rel / 0.05,
            [err_xy / 0.05, depth / 0.07, tilt / 0.35, force / 40.0, touched],
        ]).astype(np.float32)
        return np.clip(obs, -self._obs_clip, self._obs_clip)

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        rng = self._rng
        cfg = self.cfg

        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        # 1. Randomise hollow tube + base position on the workbench
        tj = float(cfg["randomization"]["tube_xy_jitter"])
        jx = float(rng.uniform(-tj, tj))
        jy = float(rng.uniform(-tj, tj))
        tube_xy = self.tube_home[:2] + np.array([jx, jy])
        self.model.body_pos[self.tube_bid][:2] = tube_xy
        self.model.body_pos[self.tube_base_bid][:2] = tube_xy
        mujoco.mj_forward(self.model, self.data)

        # 2. Pure-physics pick-up of horizontally lying peg from workbench (NO weld)
        peg_grasp_sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "peg_grasp")
        pg0 = self.data.site_xpos[peg_grasp_sid].copy()
        p_grasp = np.array([pg0[0], pg0[1], 0.017])
        q_grasp = self.kin.solve_grasp_center(p_grasp, np.array([0.0, 0.65, -0.85, 1.77, 0.0]), pitch=np.pi / 2, iters=120).q
        self.data.qpos[:5] = q_grasp
        self.data.qpos[5] = 0.0
        self.data.qpos[6:8] = JAW_OPEN
        self.data.qvel[:] = 0.0
        self.data.ctrl[:5] = q_grasp
        self.data.ctrl[5] = 0.0
        self.data.ctrl[6:8] = JAW_OPEN
        mujoco.mj_forward(self.model, self.data)

        # Close jaws smoothly onto lying peg using real 6-D friction
        for i in range(1, 181):
            s = 0.5 * (1.0 - np.cos(np.pi * i / 180))
            self.data.ctrl[6:8] = s * JAW_CLOSE
            mujoco.mj_step(self.model, self.data)
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)

        # Lift horizontal peg off table, pitch upright (pi/2 -> 0), and hover over hollow tube
        hole = self.hole_center
        pj = float(cfg["randomization"]["peg_xy_jitter"])
        zj = float(cfg["randomization"]["peg_z_jitter"])
        px = float(rng.uniform(-pj, pj))
        py = float(rng.uniform(-pj, pj))
        pz = float(hole[2] + cfg["randomization"]["peg_z_hover"] + rng.uniform(-zj, zj))

        hole_az = float(np.arctan2(hole[1] + py, hole[0] + px))
        u_hole = np.array([np.cos(hole_az), np.sin(hole_az)])
        grasp_xy_target = np.array([hole[0] + px, hole[1] + py]) - 0.007 * u_hole

        p_lift = np.array([pg0[0], pg0[1], 0.155])
        p_hover_grasp = np.array([grasp_xy_target[0], grasp_xy_target[1], pz + DEFAULT_GRASP_HEIGHT_ON_PEG])
        self._move_cartesian(p_grasp, p_lift, JAW_CLOSE, pitch0=np.pi / 2, pitch1=np.pi / 2, steps=200, n_seg=18)
        self._move_cartesian(p_lift, p_hover_grasp, JAW_CLOSE, pitch0=np.pi / 2, pitch1=0.0, steps=340, n_seg=30)
        for _ in range(int(cfg["episode"]["settle_steps"])):
            mujoco.mj_step(self.model, self.data)

        # Measure actual vertical offset between grasp_center and peg_tip after pure-physics lift
        self._grasp_z_offset = float(self.kin.current_grasp_center()[2] - self.kin.current_tip()[2])

        self.episode_steps = 0
        self._success_hold = 0
        self._prev_dist = float(np.linalg.norm(hole - self.kin.current_tip()))
        return self._obs(), {}

    # ------------------------------------------------------------------- step
    def step(self, action: int):
        cfg = self.cfg
        action = int(action)
        delta = ACTIONS[action] * float(cfg["control"]["action_delta"])

        tip_before = self.kin.current_tip()
        grasp_before = self.kin.current_grasp_center()
        target_grasp = grasp_before + delta
        target_tip = tip_before + delta
        hole = self.hole_center
        dist_before = float(np.linalg.norm(hole - tip_before))
        err_xy_before = float(np.linalg.norm((hole - tip_before)[:2]))
        z_before = float(tip_before[2])

        ws = cfg["workspace"]
        r_xy = float(np.hypot(target_tip[0], target_tip[1]))
        in_ws = (ws["z_min"] <= target_tip[2] <= ws["z_max"]) and (ws["xy_min"] <= r_xy <= ws["xy_max"])
        res = self.kin.solve_grasp_center(target_grasp, self.data.qpos[:5].copy(), iters=80) if in_ws else None
        unreachable = (not in_ws) or (res is None) or (not res.converged)

        if not unreachable:
            self.data.ctrl[:5] = res.q
        self.data.ctrl[5] = 0.0
        self.data.ctrl[6:8] = JAW_CLOSE

        for _ in range(int(cfg["control"]["substeps"])):
            mujoco.mj_step(self.model, self.data)

        tip = self.kin.current_tip()
        rel = hole - tip
        err_xy = float(np.linalg.norm(rel[:2]))
        dist = float(np.linalg.norm(rel))
        depth = self._depth()
        tilt = self._tilt()
        force = self._max_contact_force()

        rw = cfg["reward"]
        reward = 0.0
        reward -= rw["w_step"]
        reward += rw["w_align"] * float(np.exp(-((err_xy / rw["align_scale"]) ** 2)))
        reward += rw["w_align_delta"] * (err_xy_before - err_xy) / 0.005
        reward += rw["w_tilt"] * float(np.exp(-((tilt / 0.15) ** 2)))
        reward += rw["w_depth"] * (depth / rw["depth_scale"])
        reward += rw["w_approach"] * (dist_before - dist) / 0.005
        if err_xy > rw["stage_margin"] and tip[2] < z_before - 1e-4:
            reward -= rw["w_stage"]
        if force > rw["force_free"]:
            reward -= rw["w_contact"] * (force - rw["force_free"])
        if unreachable:
            reward -= rw["w_unreachable"]

        s = cfg["success"]
        ok = (
            err_xy < s["xy_tol"]
            and np.degrees(tilt) < s["tilt_tol_deg"]
            and depth >= s["depth_min"]
            and force < s["force_max"]
        )
        self._success_hold = self._success_hold + 1 if ok else 0
        success = self._success_hold >= int(s["hold_steps"])
        if success:
            reward += rw["w_success"]

        self.episode_steps += 1
        terminated = bool(success)
        truncated = self.episode_steps >= int(cfg["episode"]["max_steps"])
        if force > 120.0:
            terminated = True

        info = {
            "err_xy": err_xy,
            "depth": depth,
            "tilt_deg": float(np.degrees(tilt)),
            "force": force,
            "contacts": int(self.data.ncon),
            "success": bool(success),
            "unreachable": bool(unreachable),
            "tip": tip.copy(),
            "hole": hole.copy(),
            "action": action,
            "reward": float(reward),
        }
        self._prev_dist = dist
        return self._obs(), float(reward), terminated, truncated, info

    # ---------------------------------------------------------------- render
    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            cam = self.cfg.get("render", {}).get("camera", "overview")
            self._renderer.update_scene(self.data, camera=cam)
            return self._renderer.render()
        if self.render_mode == "human":
            import mujoco.viewer
            if self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.cam.lookat[:] = [0.20, 0.0, 0.11]
            self._viewer.cam.distance = 0.80
            self._viewer.cam.azimuth = 142
            self._viewer.cam.elevation = -26
            self._viewer.sync()
            return None
        return None

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
