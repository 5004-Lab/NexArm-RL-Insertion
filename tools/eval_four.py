"""Fair four-way evaluation: random / rule / BC warmstart / PPO end-to-end."""
import csv, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_baselines3 import PPO
from rl.env.nexarm_pick_insert_env import NexArmPickInsertEnv
from baselines.rule_full_task import RuleFullTaskPolicy
from baselines.policies import RandomPolicy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rl"
SEEDS = list(range(8000, 8050))
KEYS = ("success", "grasped", "lifted", "carried", "inserted", "released")


def run(policy, seeds):
    env = NexArmPickInsertEnv(curriculum_stage=4)
    rows = []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        pol = RuleFullTaskPolicy() if policy == "rule" else None
        done = False; k = 0; info = {}; ret = 0.0; drops = 0; prev_held = False
        while not done:
            if policy in ("bc", "ppo"):
                a, _ = policy_model.predict(obs, deterministic=True)
            elif policy == "rule":
                a = pol.act(env=env)
            else:
                a = env.action_space.sample()
            obs, r, term, trunc, info = env.step(a)
            ret += float(r); k += 1
            done = term or trunc
        rec = dict(seed=s, steps=k, ret=round(ret, 1),
                   err_xy=round(float(info.get("err_xy", 0)) * 1000, 2),
                   depth=round(float(info.get("depth", 0)) * 1000, 2),
                   tilt=round(float(info.get("tilt_deg", 0)), 2),
                   n_contacts=int(info.get("n_jaw_contacts", 0)))
        for key in KEYS:
            rec[key] = int(bool(info.get(key)))
        rows.append(rec)
    return rows


def summarise(name, rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    n = len(rows)
    print(f"{name}: {sum(r['success'] for r in rows)}/{n} success  "
          f"steps={np.mean([r['steps'] for r in rows]):.1f}  "
          f"depth={np.mean([r['depth'] for r in rows]):.1f}mm  "
          f"err={np.mean([r['err_xy'] for r in rows]):.1f}mm")
    for key in KEYS[1:]:
        print(f"   {key:9s} {sum(r[key] for r in rows)}/{n}")


if __name__ == "__main__":
    policy_model = None
    print("random ..."); summarise("random", run("random", SEEDS), OUT / "eval4_random.csv")
    print("rule ...");   summarise("rule",   run("rule",   SEEDS), OUT / "eval4_rule.csv")
    policy_model = PPO.load(str(ROOT / "checkpoints" / "rl" / "bc_ppo_bc_warmstart.zip"), device="cpu")
    print("bc ...");     summarise("bc",     run("bc",     SEEDS), OUT / "eval4_bc.csv")
    policy_model = PPO.load(str(ROOT / "checkpoints" / "rl" / "ppo_full_best.zip"), device="cpu")
    print("ppo ...");    summarise("ppo",    run("ppo",    SEEDS), OUT / "eval4_ppo.csv")
