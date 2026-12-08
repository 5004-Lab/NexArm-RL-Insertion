"""Four-policy evaluation over the full 220-degree annular sector.

Every policy drives ``NexArmPickInsertEnv(curriculum_stage=4)`` through
``env.step(action)`` only -- no welds, no teleports, no scripted takeover.

Recorded per episode: the polar placement of both objects (for the coverage
plot), all six stage flags, steps, final error / depth / tilt.

    python rl/evaluate_240.py --episodes 50 --seed0 8000
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl.env.nexarm_pick_insert_env import NexArmPickInsertEnv  # noqa: E402
from baselines.rule_full_task import RuleFullTaskPolicy  # noqa: E402

STAGES = ("grasped", "lifted", "carried", "inserted", "released", "success")


class RandomPolicy:
    def act(self, obs=None, env=None):
        return np.random.uniform(-1.0, 1.0, size=6).astype(np.float32)


class PpoPolicy:
    def __init__(self, path, deterministic=True):
        from stable_baselines3 import PPO
        self.model = PPO.load(str(path), device="cpu")
        self.deterministic = deterministic

    def act(self, obs=None, env=None):
        a, _ = self.model.predict(obs, deterministic=self.deterministic)
        return a


def polar(p):
    return float(np.hypot(p[0], p[1])), float(np.degrees(np.arctan2(p[1], p[0])))


def run(policy, episodes, seed0, policy_name, out_csv):
    env = NexArmPickInsertEnv(curriculum_stage=4)
    rows = []
    for i in range(episodes):
        seed = seed0 + i
        obs, _ = env.reset(seed=seed)
        # stateful experts (the rule policy latches _released) must be rebuilt
        if hasattr(policy, "reset"):
            policy.reset()
        peg, _ = env.kin.fk_grasp(env.data.qpos[:5])
        tip0 = env.kin.current_tip().copy()
        tube = env.hole_center.copy()
        r_peg, az_peg = polar(tip0)
        r_tube, az_tube = polar(tube)
        done = False
        info = {}
        steps = 0
        while not done:
            obs, _r, term, trunc, info = env.step(policy.act(obs=obs, env=env))
            steps += 1
            done = term or trunc
        rec = dict(policy=policy_name, seed=seed,
                   r_peg=round(r_peg * 1000, 1), az_peg=round(az_peg, 1),
                   r_tube=round(r_tube * 1000, 1), az_tube=round(az_tube, 1),
                   steps=steps,
                   err_mm=round(float(info.get("err_xy", 0.0)) * 1000, 2),
                   depth_mm=round(float(info.get("depth", 0.0)) * 1000, 1),
                   tilt_deg=round(float(info.get("tilt_deg", 0.0)), 2),
                   contact=int(info.get("n_jaw_contacts", 0)))
        for k in STAGES:
            rec[k] = int(bool(info.get(k)))
        rows.append(rec)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    rate = {k: sum(r[k] for r in rows) / len(rows) for k in STAGES}
    print(f"{policy_name:6s} success={rate['success']*100:5.1f}%  "
          f"grasp={rate['grasped']*100:5.1f}%  lift={rate['lifted']*100:5.1f}%  "
          f"carry={rate['carried']*100:5.1f}%  insert={rate['inserted']*100:5.1f}%  "
          f"release={rate['released']*100:5.1f}%  "
          f"steps={np.mean([r['steps'] for r in rows]):.1f}  -> {Path(out_csv).name}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=8000)
    ap.add_argument("--outdir", default="results/rl")
    args = ap.parse_args()
    out = ROOT / args.outdir
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(0)

    run(RandomPolicy(), args.episodes, args.seed0, "random", out / "eval240_random.csv")
    run(RuleFullTaskPolicy(), args.episodes, args.seed0, "rule", out / "eval240_rule.csv")
    for name, ckpt in (("bc", "checkpoints/rl/bc240_bc_warmstart.zip"),
                       ("ppo", "checkpoints/rl/ppo_full_240_best.zip")):
        p = ROOT / ckpt
        if p.exists():
            run(PpoPolicy(p), args.episodes, args.seed0, name,
                out / f"eval240_{name}.csv")
        else:
            print(f"{name:6s} skipped (missing {ckpt})")


if __name__ == "__main__":
    main()
