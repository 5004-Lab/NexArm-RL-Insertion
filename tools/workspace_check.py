"""Map the reachable peg-tip workspace (tool kept vertical) and test incremental moves."""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.kinematics import NexArmKinematics  # noqa: E402

HOME_Q = np.array([0.0, 0.0331, -0.709, 0.6759, 0.0])


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "scene.xml"))
    data = mujoco.MjData(model)
    kin = NexArmKinematics(model, data)

    # ---------------- reachable set in the r-z plane (q1 = 0) -----------------
    rs = np.arange(0.08, 0.421, 0.01)
    zs = np.arange(0.02, 0.361, 0.01)
    reach = np.zeros((len(zs), len(rs)), dtype=bool)
    q_seed = HOME_Q.copy()
    for iz, z in enumerate(zs):
        for ir, r in enumerate(rs):
            res = kin.solve(np.array([r, 0.0, z]), q_seed, iters=80)
            if res.pos_err < 1.0e-3 and res.axis_err < 5e-3:
                reach[iz, ir] = True
                q_seed = res.q          # warm start keeps continuity
    print(f"[workspace] reachable cells: {reach.sum()} / {reach.size} "
          f"({100.0 * reach.mean():.1f}%)  (r in [{rs[0]:.2f},{rs[-1]:.2f}], z in [{zs[0]:.2f},{zs[-1]:.2f}])")

    # rows = z (bottom -> top), print a coarse map
    print("        r:  " + " ".join(f"{r:4.2f}" for r in rs[::4]))
    for iz in range(len(zs) - 1, -1, -2):
        row = "".join("#" if reach[iz, ir] else "." for ir in range(len(rs)))
        print(f"  z={zs[iz]:4.2f}  {row}")

    # check the task-relevant column near the tube
    for r in [0.26]:
        ok = [zs[i] for i in range(len(zs)) if reach[i, int(round((r - rs[0]) / 0.01))]]
        print(f"[workspace] r={r:.2f}: reachable z from {min(ok):.2f} to {max(ok):.2f}")

    # ---------------- incremental move test (what the RL actions will do) -----
    data.qpos[:5] = HOME_Q
    data.qpos[5] = 0.0
    data.qpos[6], data.qpos[7] = 0.0114, -0.0114
    data.ctrl[:] = np.concatenate([HOME_Q, [0.0, 0.0114, -0.0114]])
    for _ in range(400):
        mujoco.mj_step(model, data)

    rng = np.random.default_rng(3)
    start = kin.current_tip()
    target = start + np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.04])
    errs, tilts = [], []
    for step in range(30):
        tip = kin.current_tip()
        d = target - tip
        if np.linalg.norm(d) < 1e-9:
            break
        waypoint = tip + d * min(1.0, 0.005 / np.linalg.norm(d))
        res = kin.solve(waypoint, data.qpos[:5].copy(), iters=80)
        data.ctrl[:5] = res.q
        for _ in range(40):
            mujoco.mj_step(model, data)
        errs.append(np.linalg.norm(target - kin.current_tip()))
        tilts.append(np.degrees(np.arccos(np.clip(kin.tool_axis() @ [0, 0, 1], -1, 1))))
    print(f"\n[incremental] 30 steps of 5 mm toward {np.round(target, 3)}")
    print(f"  final error      : {errs[-1] * 1e3:.2f} mm")
    print(f"  best error       : {min(errs) * 1e3:.2f} mm")
    print(f"  final tool tilt  : {tilts[-1]:.3f} deg")
    print(f"  max tool tilt    : {max(tilts):.3f} deg")


if __name__ == "__main__":
    main()
