"""Open the NexArm horizontal-peg pick-and-insert scene in MuJoCo's 3D viewer.

Usage
-----
    python open_scene.py              # static scene: horizontal peg on table + hollow tube
    python open_scene.py --demo       # live pure-physics pick -> stand-up -> insert -> release
    python open_scene.py --insert     # alias for --demo
    python open_scene.py --once       # run one cycle and stay at final inserted state
    python open_scene.py --debug      # also display contacts / forces / joint axes

Physics notes
-------------
The 20 mm x 100 mm peg is a genuine <freejoint/> rigid body lying horizontally
on the workbench under gravity (-9.81 m/s^2) with 6-D contact friction
(condim=6, elliptic friction cone, noslip solver) and ZERO weld constraint.
The robot pitches its wrist +90 deg downward, straddles and friction-grasps the
lying cylinder, lifts it off the table, rotates its wrist smoothly back to
0 deg in mid-air to stand the cylinder vertical, aligns over the hollow tube,
descends along Cartesian Z into the bore, opens the jaws so gravity drops the
peg onto the tube base, and retracts.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils.kinematics import NexArmKinematics  # noqa: E402

SCENE = ROOT / "assets" / "scene.xml"
JAW_OPEN = np.array([0.0, 0.0])
JAW_CLOSE = np.array([0.0205, -0.0205])


def reset_scene(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)


def build_pick_insert_schedule(model: mujoco.MjModel, data: mujoco.MjData, kin: NexArmKinematics):
    """Build a Cartesian-interpolated pure-physics pick-stand-insert command schedule.

    Returns a list of (q_arm[5], jaw[2], phase_name) per physics step (dt = 0.002 s).
    """
    peg_grasp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "peg_grasp")
    hole_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hole_mouth")
    grasp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grasp_center")

    pg0 = data.site_xpos[peg_grasp_sid].copy()
    hole_xy = data.site_xpos[hole_sid][:2].copy()
    p_start = data.site_xpos[grasp_sid].copy()
    q_cur = data.qpos[:5].copy()
    jaw_cur = JAW_OPEN.copy()

    schedule: list[tuple[np.ndarray, np.ndarray, str]] = []

    def add_hold(steps: int, label: str):
        for _ in range(steps):
            schedule.append((q_cur.copy(), jaw_cur.copy(), label))

    def add_jaw(jaw_tgt: np.ndarray, steps: int, label: str):
        nonlocal jaw_cur
        j0 = jaw_cur.copy()
        jt = np.array(jaw_tgt, float)
        for i in range(1, steps + 1):
            s = 0.5 * (1.0 - np.cos(np.pi * i / steps))
            jaw_cur = (1.0 - s) * j0 + s * jt
            schedule.append((q_cur.copy(), jaw_cur.copy(), label))

    def add_cartesian(
        p0: np.ndarray, p1: np.ndarray,
        pitch0: float, pitch1: float,
        steps: int, n_seg: int, label: str,
    ):
        nonlocal q_cur
        sps = max(1, steps // n_seg)
        for k in range(1, n_seg + 1):
            s = 0.5 * (1.0 - np.cos(np.pi * k / n_seg))
            p = (1.0 - s) * p0 + s * p1
            pitch = (1.0 - s) * pitch0 + s * pitch1
            q_next = kin.solve_grasp_center(p, q_cur, pitch=pitch, iters=100).q
            for i in range(1, sps + 1):
                a = i / sps
                q_cmd = (1.0 - a) * q_cur + a * q_next
                schedule.append((q_cmd, jaw_cur.copy(), label))
            q_cur = q_next

    # Compensate +7 mm radial jaw-tip offset from downward grasp at z=0.017 on R=10 mm lying peg
    hole_az = float(np.arctan2(hole_xy[1], hole_xy[0]))
    u_hole = np.array([np.cos(hole_az), np.sin(hole_az)])
    grasp_xy_hole = hole_xy - 0.007 * u_hole

    p_pre = np.array([pg0[0], pg0[1], 0.130])
    p_grasp = np.array([pg0[0], pg0[1], 0.017])
    p_lift = np.array([pg0[0], pg0[1], 0.155])
    p_over = np.array([grasp_xy_hole[0], grasp_xy_hole[1], 0.205])
    p_insert = np.array([grasp_xy_hole[0], grasp_xy_hole[1], 0.105])
    p_retract = np.array([grasp_xy_hole[0], grasp_xy_hole[1], 0.205])

    add_hold(150, "1_lying_on_table")
    add_cartesian(p_start, p_pre, 0.0, np.pi / 2, 280, 25, "2_approach_downward")
    add_cartesian(p_pre, p_grasp, np.pi / 2, np.pi / 2, 240, 25, "3_descend_around_peg")
    add_jaw(JAW_CLOSE, 220, "4_friction_grasp")
    add_hold(80, "4_stabilize_grasp")
    add_cartesian(p_grasp, p_lift, np.pi / 2, np.pi / 2, 280, 25, "5_lift_horizontal_peg")
    add_cartesian(p_lift, p_over, np.pi / 2, 0.0, 420, 38, "6_rotate_upright_over_tube")
    add_hold(80, "6_align_above_bore")
    add_cartesian(p_over, p_insert, 0.0, 0.0, 420, 35, "7_insert_into_hollow_tube")
    add_hold(80, "7_hold_inserted")
    add_jaw(JAW_OPEN, 180, "8_release_under_gravity")
    add_hold(180, "8_settle_on_base")
    add_cartesian(p_insert, p_retract, 0.0, 0.0, 250, 20, "9_retract_arm")
    add_hold(350, "9_done")
    return schedule


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="play full pure-physics pick-stand-insert demo")
    ap.add_argument("--insert", action="store_true", help="alias for --demo")
    ap.add_argument("--once", action="store_true", help="with --demo/--insert, run once instead of looping")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    ap.add_argument("--debug", action="store_true", help="show contact points, forces, and joint axes")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    kin = NexArmKinematics(model, data)
    reset_scene(model, data)

    for _ in range(200):
        mujoco.mj_step(model, data)

    run_demo = args.demo or args.insert
    schedule = build_pick_insert_schedule(model, data, kin) if run_demo else []

    print(f"scene: {SCENE}")
    print(f"nq={model.nq} nu={model.nu} ngeom={model.ngeom}  "
          f"cameras={[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]}")
    if run_demo:
        print(f"mode: pure-physics horizontal-peg pick & insert "
              f"({len(schedule)} steps = {len(schedule)*model.opt.timestep:.1f}s/cycle)")
    else:
        print("mode: interactive scene (drag to orbit, Tab cycles cameras, space pauses)")

    step_idx = 0
    last_label = ""
    with mujoco.viewer.launch_passive(model, data) as viewer:
        if args.debug:
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = True
        viewer.cam.distance = 0.80
        viewer.cam.lookat[:] = [0.20, 0.0, 0.11]
        viewer.cam.azimuth = 142
        viewer.cam.elevation = -26

        while viewer.is_running():
            step_start = time.time()
            if run_demo:
                if step_idx < len(schedule):
                    q_cmd, jaw_cmd, label = schedule[step_idx]
                    if label != last_label:
                        print(f"  -> {label}", flush=True)
                        last_label = label
                    data.ctrl[:5] = q_cmd
                    data.ctrl[5] = 0.0
                    data.ctrl[6:8] = jaw_cmd
                    step_idx += 1
                elif not args.once:
                    reset_scene(model, data)
                    step_idx = 0
                    last_label = ""
            mujoco.mj_step(model, data)
            viewer.sync()
            dt = model.opt.timestep / max(args.speed, 1e-6)
            slack = dt - (time.time() - step_start)
            if slack > 0:
                time.sleep(slack)


if __name__ == "__main__":
    main()
