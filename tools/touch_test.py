"""Stage-4 check: is the peg-in-hole contact physics real?

Three experiments, all driven through the actuators (nothing is teleported):

A. aligned insert   - centre the peg over the bore, descend 60 mm, measure
                      insertion depth and contact force.
B. offset insert    - shift the peg 12 mm sideways (bore clearance is 7 mm),
                      descend; the peg must jam on the rim instead of sinking.
C. wall push        - push the peg sideways into the tube wall at mid height;
                      it must be blocked, not pass through.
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
BORE_TOP = 0.078          # tube top face (z of the hole mouth)
TUBE_XY = np.array([0.26, 0.0])


def fresh(model):
    data = mujoco.MjData(model)
    data.qpos[:5] = HOME_Q
    data.qpos[6], data.qpos[7] = GRIP
    data.qvel[:] = 0
    data.ctrl[:] = np.concatenate([HOME_Q, [0.0, GRIP[0], GRIP[1]]])
    for _ in range(400):
        mujoco.mj_step(model, data)
    return data


def max_contact_force(model, data):
    """Largest normal contact impulse currently reported (N, approx)."""
    if data.ncon == 0:
        return 0.0
    best = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        f = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, f)
        best = max(best, abs(f[0]))
    return best


def goto(model, data, kin, target, step=0.003, settle=40, iters=60):
    for _ in range(iters):
        tip = kin.current_tip()
        d = target - tip
        if np.linalg.norm(d) < 6e-4:
            break
        wp = tip + d * min(1.0, step / max(np.linalg.norm(d), 1e-9))
        res = kin.solve(wp, data.qpos[:5].copy(), iters=120)
        if not res.converged:
            print(f"    [warn] IK not converged: {res.pos_err*1e3:.2f} mm")
            break
        data.ctrl[:5] = res.q
        for _ in range(settle):
            mujoco.mj_step(model, data)
    return kin.current_tip()


def descend_recording(model, data, kin, xy, z_from, z_to, dz=0.003):
    """Descend at constant XY, record depth / contacts / force per step."""
    xs, ds, ns, fs = [], [], [], []
    z = z_from
    while z > z_to:
        z = max(z_to, z - dz)
        tip = goto(model, data, kin, np.array([xy[0], xy[1], z]), step=0.003)
        depth = max(0.0, BORE_TOP - tip[2])
        xs.append(tip[2])
        ds.append(depth)
        ns.append(data.ncon)
        fs.append(max_contact_force(model, data))
        if data.ncon and fs[-1] > 400:
            break
    return xs, ds, ns, fs


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "scene.xml"))

    print("=" * 68)
    print("A. aligned insert  (peg centred over the bore)")
    data = fresh(model)
    kin = NexArmKinematics(model, data)
    tip0 = kin.current_tip()
    print(f"   start tip={np.round(tip0,4)}")
    goto(model, data, kin, np.array([TUBE_XY[0], TUBE_XY[1], 0.150]), step=0.004)
    zs, ds, ns, fs = descend_recording(model, data, kin, TUBE_XY, 0.150, 0.045)
    print(f"   descended {len(zs)} steps, final tip z={zs[-1]:.4f}, "
          f"insertion depth={ds[-1]*1e3:.1f} mm, max contact force={max(fs):.1f} N")
    print(f"   contacts per step: {ns[:6]} ... {ns[-3:]}")
    print(f"   pierced floor? tip z={zs[-1]:.4f} (tube bottom at 0.008) -> "
          f"{'NO' if zs[-1] > 0.006 else 'YES'}")

    print("=" * 68)
    print("B. offset insert   (peg 12 mm off centre, bore clearance 7 mm)")
    data = fresh(model)
    kin = NexArmKinematics(model, data)
    goto(model, data, kin, np.array([TUBE_XY[0] + 0.012, TUBE_XY[1] + 0.004, 0.150]), step=0.004)
    zs2, ds2, ns2, fs2 = descend_recording(model, data, kin, np.array([TUBE_XY[0] + 0.012, TUBE_XY[1] + 0.004]), 0.150, 0.045)
    print(f"   final tip z={zs2[-1]:.4f}, apparent depth={ds2[-1]*1e3:.1f} mm, "
          f"max contact force={max(fs2):.1f} N")
    print(f"   -> jammed on the rim: {'YES' if zs2[-1] > 0.085 else 'NO (sank through!)'}")

    print("=" * 68)
    print("C. side push into the tube wall (peg at z=0.10, push +x)")
    data = fresh(model)
    kin = NexArmKinematics(model, data)
    tip = goto(model, data, kin, np.array([TUBE_XY[0] - 0.060, TUBE_XY[1], 0.045]), step=0.004)
    print(f"   start tip={np.round(tip,4)}")
    for k in range(14):
        tgt = np.array([min(TUBE_XY[0] + 0.010, tip[0] + 0.003), TUBE_XY[1], 0.045])
        tip = goto(model, data, kin, tgt, step=0.003)
        f = max_contact_force(model, data)
        if data.ncon:
            print(f"   push {k}: tip x={tip[0]:.4f} contacts={data.ncon} force={f:.1f} N")
            break
    print(f"   final tip x={tip[0]:.4f}; tube outer wall at x={TUBE_XY[0]-0.023:.4f}, "
          f"peg radius 0.01 -> blocked at x<={TUBE_XY[0]-0.023-0.01:.4f}")

    print("=" * 68)
    print(f"scene loaded from {ROOT / 'assets' / 'scene.xml'}")


if __name__ == "__main__":
    main()
