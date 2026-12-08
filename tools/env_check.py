"""Smoke test for the Gymnasium environment (no GUI)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.nexarm_insertion_env import NexArmPegInsertionEnv, ACTION_NAMES  # noqa: E402

env = NexArmPegInsertionEnv()
print("obs_space", env.observation_space, "\naction_space", env.action_space)

obs, info = env.reset(seed=3)
print(f"\nreset obs={np.round(obs,3)}")
print(f"  hole={np.round(env.hole_center,4)} tip={np.round(env.kin.current_tip(),4)}")
print(f"  tube body_pos={np.round(env.model.body_pos[env.tube_bid],4)}")

rng = np.random.default_rng(0)
total = 0.0
for t in range(12):
    a = int(rng.integers(0, 6))
    obs, r, term, trunc, info = env.step(a)
    total += r
    print(f"  step {t:2d} a={ACTION_NAMES[a]} r={r:+7.3f} err_xy={info['err_xy']*1e3:6.2f}mm "
          f"depth={info['depth']*1e3:6.2f}mm tilt={info['tilt_deg']:4.2f} ncon={info['contacts']} "
          f"tip={np.round(info['tip'],3)}")
    if term or trunc:
        print("  -> episode end", term, trunc)
        break
print(f"total reward {total:.3f}")

# second reset must give a different hole position (randomisation works)
o2, _ = env.reset(seed=4)
print(f"\nreset#2 hole={np.round(env.hole_center,4)} peg_tip={np.round(env.kin.current_tip(),4)}")

img = env.render()
print("render rgb_array", None if img is None else img.shape)
env.close()

env2 = NexArmPegInsertionEnv(render_mode="rgb_array")
env2.reset(seed=1)
img = env2.render()
print("renderer image", img.shape, img.dtype, int(img.mean()))
env2.close()
print("OK")
