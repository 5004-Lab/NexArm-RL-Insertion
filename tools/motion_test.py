"""Motion smoke test: drive the NexArm with its position actuators and record a GIF.

Verifies that
  * the MJCF loads and is physically stable under gravity,
  * every joint follows its position actuator command,
  * the end-effector really moves through MuJoCo physics (no teleporting),
  * the held peg stays attached to the gripper.
"""
from __future__ import annotations

import sys
from pathlib import Path

import imageio.v2 as iio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "scene.xml"
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# q=[0, 0.0331, -0.709, 0.6759, 0, 0, 0.0114, -0.0114] -> peg tip at (0.26, 0, 0.17)
Q_HOME = np.array([0.0, 0.0331, -0.709, 0.6759, 0.0, 0.0, 0.0114, -0.0114])
GRIP_CLOSED = -0.0114


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    data.qpos[:] = Q_HOME
    data.ctrl[:] = Q_HOME
    data.ctrl[6], data.ctrl[7] = -GRIP_CLOSED, GRIP_CLOSED
    mujoco.mj_forward(model, data)

    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper_link")
    pid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "peg_tip")
    print(f"[info] nq={model.nq} nu={model.nu} ngeom={model.ngeom}")
    print(f"[home] gripper_link={np.round(data.xpos[gid], 4)}  peg_tip={np.round(data.site_xpos[pid], 4)}")

    # ---- settle under gravity -------------------------------------------------
    for _ in range(500):
        mujoco.mj_step(model, data)
    err = np.abs(data.qpos[:8] - Q_HOME)
    print(f"[settle] max joint tracking err = {err.max() * 1e3:.3f} mrad/mm  |  peg_tip z = {data.site_xpos[pid][2]:.4f}")

    # ---- sinusoidal sweep -----------------------------------------------------
    renderer = mujoco.Renderer(model, 720, 960)
    frames, traj = [], []
    dt = model.opt.timestep
    for k in range(1500):                       # 3.0 s
        t = k * dt
        data.ctrl[0] = 0.50 * np.sin(2 * np.pi * 0.30 * t)
        data.ctrl[1] = 0.0331 + 0.10 * np.sin(2 * np.pi * 0.55 * t)
        data.ctrl[2] = -0.709 - 0.10 * np.sin(2 * np.pi * 0.55 * t)
        data.ctrl[3] = 0.6759 + 0.05 * np.sin(2 * np.pi * 0.55 * t + 1.0)
        mujoco.mj_step(model, data)
        traj.append(np.concatenate([data.xpos[gid], data.site_xpos[pid]]))
        if k % 25 == 0:
            renderer.update_scene(data, camera="overview")
            frames.append(renderer.render())
    renderer.close()

    traj = np.asarray(traj)
    span = traj.max(0) - traj.min(0)
    print(f"[sweep] gripper travelled dx={span[0] * 1e3:.1f} dy={span[1] * 1e3:.1f} dz={span[2] * 1e3:.1f} mm")
    print(f"[sweep] peg tip  travelled dx={span[3] * 1e3:.1f} dy={span[4] * 1e3:.1f} dz={span[5] * 1e3:.1f} mm")

    # peg rigidly attached -> distance gripper->peg tip constant
    d_rig = np.linalg.norm(traj[:, 0:3] - traj[:, 3:6], axis=1)
    print(f"[sweep] gripper<->peg_tip distance = {d_rig.mean():.5f} +- {d_rig.std():.2e} m (should be constant)")

    # final frame qpos vs ctrl
    err = np.abs(data.qpos[:8] - np.asarray(data.ctrl))
    print(f"[sweep] final tracking err (rad / m) = {np.round(err, 4)}")

    iio.mimsave(FIG / "motion_test.gif", frames, duration=0.12, loop=0)
    iio.imwrite(FIG / "motion_test_last.png", frames[-1])
    print(f"[out] {FIG / 'motion_test.gif'}  ({len(frames)} frames)")


if __name__ == "__main__":
    sys.exit(main())
