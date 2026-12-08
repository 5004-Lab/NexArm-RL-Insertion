"""Fair three-policy comparison: Random / Rule-based / PPO.

All policies drive the SAME env through env.step().  The PPO branch loads the
matching VecNormalize statistics (training and evaluation must preprocess
observations identically) and never falls back to the rule policy.
"""
from __future__ import annotations
import argparse, csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from rl.env.nexarm_pick_insert_env import NexArmPickInsertEnv
from baselines.rule_full_task import RuleFullTaskPolicy


def make_ppo(path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    model = PPO.load(str(path), device="cpu")
    return model


def run(policy_name, seeds, out_csv, ppo_path=None, ppo_vecnorm=None, stage=4):
    env = NexArmPickInsertEnv(curriculum_stage=stage)
    rows = []
    if policy_name == "ppo":
        from stable_baselines3 import PPO
        import pickle
        model = PPO.load(str(ppo_path), device="cpu")
        vec = pickle.load(open(ppo_vecnorm, "rb")) if ppo_vecnorm else None
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        rule = RuleFullTaskPolicy() if policy_name == "rule" else None
        done = False; k = 0; info = {}
        while not done and k < 400:
            if policy_name == "random":
                a = env.action_space.sample()
            elif policy_name == "rule":
                a = rule.act(env=env)
            else:
                o = vec.normalize_obs(obs[None])[0] if vec is not None else obs
                a, _ = model.predict(o, deterministic=True)
            obs, _, t, tr, info = env.step(a)
            done = t or tr; k += 1
        rows.append(dict(seed=seed, success=int(bool(info.get("success"))), steps=k,
                         err_xy=float(info.get("err_xy", 0)), depth=float(info.get("depth", 0)),
                         tilt_deg=float(info.get("tilt_deg", 0)),
                         grasped=int(bool(info.get("grasped"))), lifted=int(bool(info.get("lifted"))),
                         carried=int(bool(info.get("carried"))), inserted=int(bool(info.get("inserted"))),
                         released=int(bool(info.get("released")))))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    succ = sum(r["success"] for r in rows)
    print(f"{policy_name}: {succ}/{len(rows)} success  "
          f"mean_steps={np.mean([r['steps'] for r in rows]):.1f}  "
          f"err={np.mean([r['err_xy'] for r in rows])*1000:.2f}mm  "
          f"depth={np.mean([r['depth'] for r in rows])*1000:.1f}mm")
    for st in ("grasped", "lifted", "carried", "inserted", "released"):
        print(f"   {st:9s} {sum(r[st] for r in rows):3d}/{len(rows)}")
    return succ, len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, choices=["random", "rule", "ppo"])
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default="results/rl/eval_three.csv")
    ap.add_argument("--ppo", default=None)
    ap.add_argument("--vecnorm", default=None)
    ap.add_argument("--stage", type=int, default=4)
    a = ap.parse_args()
    run(a.policy, range(5000, 5000 + a.episodes), a.out, a.ppo, a.vecnorm, a.stage)
