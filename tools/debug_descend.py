"""Debug: why does a 10 mm descend step move the peg tip by 50 mm?"""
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


def show(tag, kin, data):
    tip = kin.current_tip()
    ax = kin.tool_axis()
    tilt = np.degrees(np.arccos(np.clip(ax @ [0, 0, 1], -1, 1)))
    print(f"{tag:14s} tip={np.round(tip,4)} q={np.round(data.qpos[:4],3)} tilt={tilt:5.2f} ncon={data.ncon}")


model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "scene.xml"))
data = mujoco.MjData(model)
kin = NexArmKinematics(model, data)
data.qpos[:5] = HOME_Q
data.qpos[6], data.qpos[7] = GRIP
data.qvel[:] = 0
data.ctrl[:] = np.concatenate([HOME_Q, [0.0, GRIP[0], GRIP[1]]])
for _ in range(400):
    mujoco.mj_step(model, data)
show("settled", kin, data)

tip0 = kin.current_tip()
for k, dz in enumerate([-0.010, -0.010, -0.010]):
    target = tip0 + np.array([0, 0, dz * (k + 1)])
    q_cur = data.qpos[:5].copy()
    res = kin.solve(target, q_cur, iters=120)
    print(f"\n--- step {k}: target={np.round(target,4)}")
    print(f"    IK q={np.round(res.q,3)} pos_err={res.pos_err*1e3:.2f}mm axis_err={np.degrees(res.axis_err):.3f}deg conv={res.converged} it={res.iters}")
    data.ctrl[:5] = res.q
    for i in range(400):
        mujoco.mj_step(model, data)
        if i in (45, 150, 399):
            show(f"  after {i+1}", kin, data)
    print(f"    final qpos={np.round(data.qpos[:4],3)} ctrl={np.round(data.ctrl[:4],3)}")
