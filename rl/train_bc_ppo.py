"""BC warmstart + PPO fine-tune for the end-to-end NexArm pick-insert task."""
import argparse, csv, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rl.env.nexarm_pick_insert_env import NexArmPickInsertEnv
from baselines.rule_full_task import RuleFullTaskPolicy

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "rl"
CKPT.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "results" / "rl"
LOG.mkdir(parents=True, exist_ok=True)

GAMMA = 0.99


def make_env(stage=4, seed=None):
    def _init():
        env = NexArmPickInsertEnv(curriculum_stage=stage)
        env.reset(seed=seed if seed is not None else 0)
        return env
    return _init


def collect_expert(n_episodes=300, seed0=1000):
    env = NexArmPickInsertEnv(curriculum_stage=4)
    obs_list, act_list, rew_list, ep_list = [], [], [], []
    ok = 0
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + i)
        pol = RuleFullTaskPolicy()
        done = False
        ep_o, ep_a, ep_r = [], [], []
        while not done:
            a = pol.act(env=env)
            ep_o.append(obs.copy())
            ep_a.append(np.asarray(a, dtype=np.float32))
            obs, r, term, trunc, info = env.step(a)
            ep_r.append(float(r))
            done = term or trunc
        if info.get("success"):
            ok += 1
            T = len(ep_r)
            G = np.zeros(T, dtype=np.float32)
            acc = 0.0
            for t in reversed(range(T)):
                acc = ep_r[t] + GAMMA * acc
                G[t] = acc
            obs_list.append(np.stack(ep_o))
            act_list.append(np.stack(ep_a))
            rew_list.append(G)
            ep_list.append(i)
        if (i + 1) % 50 == 0:
            print(f"  expert {i+1}/{n_episodes} success={ok}", flush=True)
    O = np.concatenate(obs_list).astype(np.float32)
    A = np.concatenate(act_list).astype(np.float32)
    G = np.concatenate(rew_list).astype(np.float32)
    print(f"expert trajectories: {ok}/{n_episodes}  samples={len(O)}", flush=True)
    return O, A, G

def train_bc(model, O, A, G, epochs=60, critic_epochs=30, lr=1e-3, batch=256):
    """Warm-start actor with behaviour cloning and critic with return regression."""
    policy = model.policy
    pol_net = policy.mlp_extractor.policy_net
    act_net = policy.action_net
    opt = torch.optim.Adam(list(pol_net.parameters()) + list(act_net.parameters()), lr=lr)
    Ot = torch.as_tensor(O)
    At = torch.as_tensor(A)
    n = len(O)
    for ep in range(epochs):
        idx = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, batch):
            b = idx[s:s + batch]
            dist = policy.get_distribution(Ot[b])
            loss = F.mse_loss(dist.distribution.mean, At[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(b)
        if (ep + 1) % 20 == 0:
            print(f"  [BC actor] epoch {ep+1}/{epochs} mse={tot/n:.5f}", flush=True)
    opt2 = torch.optim.Adam(
        list(policy.mlp_extractor.value_net.parameters())
        + list(policy.value_net.parameters()), lr=lr)
    Gt = torch.as_tensor(G)
    for ep in range(critic_epochs):
        idx = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, batch):
            b = idx[s:s + batch]
            v = policy.predict_values(Ot[b]).flatten()
            loss = F.mse_loss(v, Gt[b])
            opt2.zero_grad(); loss.backward(); opt2.step()
            tot += float(loss.detach()) * len(b)
        if (ep + 1) % 10 == 0:
            print(f"  [BC critic] epoch {ep+1}/{critic_epochs} mse={tot/n:.4f}", flush=True)
    with torch.no_grad():
        model.policy.log_std.fill_(-2.3)
    print("  log_std set to -2.3 (std=0.10)", flush=True)


def evaluate(model, seeds, stage=4):
    env = NexArmPickInsertEnv(curriculum_stage=stage)
    stats = dict(success=0, grasped=0, lifted=0, carried=0, inserted=0,
                 released=0, steps=0.0, ret=0.0)
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        done = False; k = 0; ret = 0.0; info = {}
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            ret += float(r); k += 1
            done = term or trunc
        for key in ("success", "grasped", "lifted", "carried", "inserted", "released"):
            stats[key] += int(bool(info.get(key)))
        stats["steps"] += k
        stats["ret"] += ret
    n = max(1, len(seeds))
    for key in ("steps", "ret"):
        stats[key] /= n
    for key in ("success", "grasped", "lifted", "carried", "inserted", "released"):
        stats[key] = stats[key] / n
    return stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--timesteps", type=int, default=81920)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--dagger", type=int, default=100)
    ap.add_argument("--tag", default="bc_ppo")
    args = ap.parse_args()

    t0 = time.time()
    O, A, G = collect_expert(args.episodes, 1000)
    np.savez_compressed(LOG / f"{args.tag}_bc_data.npz", obs=O, act=A, ret=G)

    venv = SubprocVecEnv([make_env(4, None) for _ in range(args.nproc)])
    model = PPO("MlpPolicy", venv,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
                learning_rate=5e-5, clip_range=0.1, ent_coef=0.001, gamma=GAMMA,
                gae_lambda=0.95, n_steps=1024, batch_size=128, n_epochs=5,
                device="cpu", verbose=0)
    train_bc(model, O, A, G)
    model.save(str(CKPT / f"{args.tag}_bc_warmstart.zip"))

    bc_stats = evaluate(model, range(5000, 5020))
    print("BC-only eval:", {k: round(float(v), 3) for k, v in bc_stats.items()}, flush=True)

    rows, best, best_path = [], -1.0, CKPT / "ppo_full_best.zip"
    for it in range(args.timesteps // 8192):
        model.learn(total_timesteps=8192, reset_num_timesteps=False)
        st = evaluate(model, range(6000, 6010))
        rec = {k: round(float(v), 4) for k, v in st.items()}
        rec["iter"] = it + 1
        rec["timesteps"] = (it + 1) * 8192
        rows.append(rec)
        print(f"  PPO iter {it+1}: success={st['success']:.2f} lifted={st['lifted']:.2f} "
              f"carried={st['carried']:.2f} inserted={st['inserted']:.2f} "
              f"ret={st['ret']:.1f} steps={st['steps']:.0f}", flush=True)
        with open(LOG / f"{args.tag}_log.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        if st["success"] > best:
            best = st["success"]
            model.save(str(best_path))
    venv.close()
    print("done in", round(time.time() - t0, 1), "s; best eval success", best, flush=True)


if __name__ == "__main__":
    main()
