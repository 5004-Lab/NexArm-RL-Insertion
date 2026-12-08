"""Stage-3 check: incremental peg-tip control through real MuJoCo physics.

The workspace scan (tools/workspace_check.py) shows that with the tool held
vertical this 4-DoF arm can reach z in roughly [0.02, 0.18] m and r in
[0.10, 0.40] m - it cannot lift high above the table.  So the reach test uses
small increments (<= 5 mm) around the operating point, which is exactly what
the RL actions will do.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.kinematics import NexArmKinematics  # noqa: E402

HOME_Q = np.array([0.0, 0.0331, -0.709, 0.6759, 0.0])
GRIP = (0.0114, -0.0114)


def reset_arm(model, data, kin):
    data.qpos[:5] = HOME_Q
    data.qpos[5] = 0.0
    data.qpos[6], data.qpos[7] = GRIP
    data.qvel[:] = 0.0
    data.ctrl[:] = np.concatenate([HOME_Q, [0.0, GRIP[0], GRIP[1]]])
    for _ in range(500):
        mujoco.mj_step(model, data)
    return kin.current_tip()


def move_to(model, data, kin, target, step=0.004, settle=45, max_iter=40):
    """Closed-loop: re-solve IK from the measured joint state every chunk."""
    for _ in range(max_iter):
        tip = kin.current_tip()
        d = target - tip
        if np.linalg.norm(d) < 5e-4:
            break
        wp = tip + d * min(1.0, step / max(np.linalg.norm(d), 1e-9))
        res = kin.solve(wp, data.qpos[:5].copy(), iters=80)
        data.ctrl[:5] = res.q
        for _ in range(settle):
            mujoco.mj_step(model, data)
    return np.linalg.norm(target - kin.current_tip())


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "scene.xml"))
    data = mujoco.MjData(model)
    kin = NexArmKinematics(model, data)

    tip0 = reset_arm(model, data, kin)
    print(f"[home] peg_tip={np.round(tip0, 4)}  tilt={np.degrees(np.arccos(kin.tool_axis() @ [0,0,1])):.3f} deg")

    rng = np.random.default_rng(11)
    errs, tilts = [], []
    for trial in range(20):
        reset_arm(model, data, kin)
        tgt = tip0 + np.array([rng.uniform(-0.015, 0.015),
                               rng.uniform(-0.015, 0.015),
                               rng.uniform(-0.05, 0.005)])
        e = move_to(model, data, kin, tgt)
        tilt = np.degrees(np.arccos(np.clip(kin.tool_axis() @ [0, 0, 1], -1, 1)))
        errs.append(e)
        tilts.append(tilt)
        print(f"  trial {trial:2d}: target={np.round(tgt,3)}  err={e*1e3:6.2f} mm  tilt={tilt:5.2f} deg")

    errs = np.array(errs)
    tilts = np.array(tilts)
    print(f"\n[reach] err mean={errs.mean()*1e3:.2f} mm  max={errs.max()*1e3:.2f} mm  "
          f"succ(<5mm)={100*np.mean(errs<0.005):.0f}%")
    print(f"[reach] tilt mean={tilts.mean():.2f} deg  max={tilts.max():.2f} deg")

    # vertical descent accuracy (the motion that matters for insertion)
    reset_arm(model, data, kin)
    zs = np.arange(tip0[2], 0.055, -0.01)
    got = []
    for z in zs:
        e = move_to(model, data, kin, np.array([tip0[0], tip0[1], z]), step=0.003)
        got.append(kin.current_tip()[2])
        print(f"  descend to z={z:.3f} -> {got[-1]:.4f}  (err {1e3*(got[-1]-z):+.2f} mm)")
    print(f"[descend] mean |z err| = {1e3*np.mean(np.abs(np.array(got)-zs)):.2f} mm")


if __name__ == "__main__":
    main()
