"""Evaluation harness: Random / Rule-based / PPO on identical test conditions.

Every policy is scored on the *same* seeded scenarios and the same success
criteria.  Outputs ``results/rl/eval_<policy>_<condition>.csv`` plus a summary
JSON used by the report and the figures.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]

CONDITIONS = {
    # name: (peg_xy_jitter, tube_xy_jitter, peg_yaw_jitter, desc)
    "fixed":      (0.000, 0.000, 0.0, "fixed pose, fixed tube"),
    "peg_pos":    (0.020, 0.000, 0.0, "random peg position"),
    "peg_yaw":    (0.000, 0.000, 0.6, "random peg orientation"),
    "tube_pos":   (0.000, 0.020, 0.0, "random tube position"),
    "both":       (0.020, 0.020, 0.6, "random peg and tube"),
}


def make_env(condition: str, seed: int):
    from rl.env.nexarm_pick_insert_env import NexArmPickInsertEnv
    env = NexArmPickInsertEnv(curriculum_stage=4)
    pj, tj, yj, _ = CONDITIONS[condition]
    env.cfg["randomization"]["peg_xy_jitter"] = pj
    env.cfg["randomization"]["tube_xy_jitter"] = tj
    env.cfg["randomization"]["peg_yaw_jitter"] = yj
    return env


# ------------------------------------------------------------------ policies
class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        return self.rng.uniform(-1, 1, 6).astype(np.float32)


class RulePolicy:
    """Hand-written controller: approach the peg, close, lift, carry over the
    bore, descend, release.  No learning."""
    name = "rule"

    def __init__(self):
        self.phase = 0

    def reset(self):
        self.phase = 0

    def act(self, obs, env):
        """Stage-3 style controller: align over the bore, descend, release."""
        tip = env.get_peg_tip()
        hole = env.hole_center
        d = hole[:2] - tip[:2]
        a = np.zeros(6, dtype=np.float32)

        if np.linalg.norm(d) > 0.006:
            # proportional alignment, jaws stay closed
            a[0] = float(np.clip(d[0] * 60.0, -1, 1))
            a[1] = float(np.clip(d[1] * 60.0, -1, 1))
            a[5] = 1.0
        else:
            depth = env._depth()
            if depth < 0.035:
                # keep servoing XY while descending (peg tip drifts otherwise)
                a[0] = float(np.clip(d[0] * 40.0, -0.5, 0.5))
                a[1] = float(np.clip(d[1] * 40.0, -0.5, 0.5))
                a[2] = -1.0
                a[5] = 1.0
            else:
                a[5] = -1.0          # release
        return a


class PPOPolicy:
    name = "ppo"

    def __init__(self, path: Path, vecnorm: Path | None):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        self.model = PPO.load(str(path), device="cpu")
        self.vn_path = vecnorm
        self.vec = DummyVecEnv([lambda: make_env("fixed", 0)])
        if vecnorm and Path(vecnorm).exists():
            self.vec = VecNormalize.load(str(vecnorm), self.vec)
            self.vec.training = False
            self.vec.norm_reward = False
            self.model.set_env(self.vec)
        else:
            self.vec = None

    def act(self, obs, env):
        o = np.asarray(obs, dtype=np.float32)[None]
        if self.vec is not None:
            o = self.vec.normalize_obs(o)
        a, _ = self.model.predict(o, deterministic=True)
        return np.asarray(a[0], dtype=np.float64)


# ------------------------------------------------------------------ runner
def run_episode(policy, env, seed: int, max_steps=200):
    obs, info = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    done = False
    k = 0
    while not done and k < max_steps:
        a = policy.act(obs, env)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        k += 1
    return {
        "success": bool(info.get("success")),
        "stage": int(info.get("stage", 0)),
        "steps": k,
        "err_mm": round(float(info.get("err_xy", 0)) * 1000, 2),
        "depth_mm": round(float(info.get("depth", 0)) * 1000, 2),
        "tilt_deg": round(float(info.get("tilt_deg", 0)), 2),
    }


def evaluate(policy, condition: str, n: int, seed0: int):
    rows = []
    for i in range(n):
        env = make_env(condition, seed0 + i)
        try:
            rows.append(run_episode(policy, env, seed0 + i))
        finally:
            env.close()
    ok = sum(r["success"] for r in rows)
    return {
        "condition": condition, "n": n,
        "success_rate": ok / n,
        "mean_stage": float(np.mean([r["stage"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_err_mm": float(np.mean([r["err_mm"] for r in rows])),
        "mean_depth_mm": float(np.mean([r["depth_mm"] for r in rows])),
    }, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="rule", choices=["random", "rule", "ppo"])
    ap.add_argument("--condition", default="all")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=90000)
    ap.add_argument("--model", default=str(ROOT / "checkpoints" / "rl" / "s4.zip"))
    ap.add_argument("--vecnorm", default=str(ROOT / "checkpoints" / "rl" / "s4_vecnorm.pkl"))
    args = ap.parse_args()

    if args.policy == "random":
        pol = RandomPolicy(seed=args.seed)
    elif args.policy == "rule":
        pol = RulePolicy()
    else:
        pol = PPOPolicy(Path(args.model), Path(args.vecnorm))

    conds = list(CONDITIONS) if args.condition == "all" else [args.condition]
    out_dir = ROOT / "results" / "rl"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for c in conds:
        s, rows = evaluate(pol, c, args.episodes, args.seed)
        summary.append(s)
        with open(out_dir / f"eval_{args.policy}_{c}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"[{args.policy:6s}] {c:9s} success={s['success_rate']*100:5.1f}% "
              f"stage={s['mean_stage']:.2f} steps={s['mean_steps']:.1f} "
              f"err={s['mean_err_mm']:.1f}mm depth={s['mean_depth_mm']:.1f}mm")
    (out_dir / f"summary_{args.policy}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
