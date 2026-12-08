"""Solve an IK posture that holds the peg vertically above the hole.

The arm is a planar 3R chain (joint2/3/4 share the world-y axis) on top of a
base yaw (joint1).  Keeping the tool axis vertical therefore reduces to
q2 + q3 + q4 = 0, which we add as an equality row to the damped-least-squares
position IK.  joint5 (tool roll) and the gripper stay at 0.
"""
from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "scene.xml"
ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4"]
JAW_OPEN_GRIP = -0.0114


def make_ctx():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "peg_tip")
    qadr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS]
    dadr = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS]
    jr = model.jnt_range[[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]]
    return model, data, tip, qadr, dadr, jr


def set_q(model, data, qadr, q):
    data.qpos[:] = 0.0
    data.qpos[qadr] = q
    for name in ("right_jaw_joint", "left_jaw_joint"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        sign = -1.0 if "right" in name else 1.0
        data.qpos[model.jnt_qposadr[jid]] = sign * JAW_OPEN_GRIP
    mujoco.mj_forward(model, data)


def ik(model, data, tip, qadr, dadr, jr, target, q0, iters=400, lam=1e-4):
    q = np.array(q0, float)
    jacp = np.zeros((3, model.nv))
    for _ in range(iters):
        set_q(model, data, qadr, q)
        err_p = np.asarray(target) - data.site_xpos[tip]
        vertical_err = -(q[1] + q[2] + q[3])
        jacp[:] = 0.0
        mujoco.mj_jacSite(model, data, jacp, None, tip)
        J = np.zeros((4, 4))
        J[:3, :] = jacp[:, dadr]
        J[3, :] = [0.0, 1.0, 1.0, 1.0]
        err = np.concatenate([err_p, [vertical_err]])
        if np.linalg.norm(err) < 1e-5:
            break
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(4), err)
        q = np.clip(q + np.clip(dq, -0.25, 0.25), jr[:, 0], jr[:, 1])
    set_q(model, data, qadr, q)
    return q, np.linalg.norm(np.asarray(target) - data.site_xpos[tip])


def main():
    model, data, tip, qadr, dadr, jr = make_ctx()
    print("joint ranges:", np.round(jr, 3).tolist())

    best = None
    targets = [(0.26, 0.0, 0.170)]
    starts = [[0, 0, 0, 0], [0, 0.4, -0.8, 0.4], [0, 0.6, -1.2, 0.6],
              [0, 0.2, -0.4, 0.2], [0, 1.0, -1.8, 0.8], [0, -0.3, 0.6, -0.3]]
    for tgt in targets:
        for s in starts:
            q, e = ik(model, data, tip, qadr, dadr, jr, tgt, s)
            if best is None or e < best[1]:
                best = (q.copy(), e, tgt)
            print(f"target={tgt} start={np.round(s,2)} -> q={np.round(q,4)} err={e*1000:.2f}mm")

    q, e, tgt = best
    set_q(model, data, qadr, q)
    print("\nBEST", np.round(q, 4), "err", round(e * 1000, 3), "mm")
    print("peg_tip", np.round(data.site_xpos[tip], 4))
    # verify tool axis
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper_link")
    R = data.xmat[gid].reshape(3, 3)
    print("gripper z-axis (world)", np.round(R[:, 2], 4), " dot with +z:", round(float(R[2, 2]), 4))
    print("sum q2+q3+q4 =", round(float(q[1] + q[2] + q[3]), 6))

    cfg = ROOT / "configs"
    cfg.mkdir(exist_ok=True)
    (cfg / "posture.json").write_text(json.dumps({
        "target_peg_tip": list(tgt),
        "q_arm": [float(x) for x in q],
        "ik_error_m": float(e),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
