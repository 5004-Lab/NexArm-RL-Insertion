"""PPO training entry point for the NexArm pick-and-insert task.

Usage
-----
    python rl/train.py --stage 1 --steps 20000
    python rl/train.py --stage 4 --steps 300000 --resume checkpoints/rl/stage3.zip

The curriculum runs stage by stage: each stage trains a fresh (or resumed)
policy on a progressively harder initial condition, and the model is carried
forward to the next stage.  Stage 4 is the full task.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]


def build_env(stage: int, seed: int = 0, render_mode=None):
    from rl.env.nexarm_pick_insert_env import NexArmPickInsertEnv
    return NexArmPickInsertEnv(curriculum_stage=stage, render_mode=render_mode)


def make_ppo(env, cfg: dict, seed: int = 0, tensorboard: str | None = None):
    from stable_baselines3 import PPO

    p = cfg["ppo"]
    return PPO(
        "MlpPolicy", env,
        learning_rate=p["learning_rate"],
        gamma=p["gamma"],
        gae_lambda=p["gae_lambda"],
        clip_range=p["clip_range"],
        n_steps=p["n_steps"],
        batch_size=p["batch_size"],
        n_epochs=p["n_epochs"],
        ent_coef=p.get("ent_coef", 0.0),
        vf_coef=p.get("vf_coef", 0.5),
        max_grad_norm=p.get("max_grad_norm", 0.5),
        policy_kwargs=dict(net_arch=p.get("net_arch", [64, 64])),
        tensorboard_log=tensorboard,
        seed=seed,
        verbose=1,
    )


def train_stage(stage: int, steps: int, cfg: dict, seed: int, resume: Path | None,
                tag: str):
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    env = DummyVecEnv([lambda: build_env(stage, seed)])
    env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=5.0)

    from stable_baselines3 import PPO
    if resume and Path(resume).exists():
        model = PPO.load(str(resume), env=env, device="cpu")
        print(f"[resume] {resume}")
    else:
        model = make_ppo(env, cfg, seed)

    eval_env = DummyVecEnv([lambda: build_env(stage, seed + 1000)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False,
                            clip_obs=5.0, training=False)
    eval_env.obs_rms = env.obs_rms
    eval_cb = EvalCallback(eval_env, best_model_save_path=str(ROOT / "checkpoints" / "rl" / f"{tag}_best"),
                           log_path=str(ROOT / "results" / "rl"), eval_freq=max(2000, steps // 10),
                           n_eval_episodes=10, deterministic=True, verbose=0)

    t0 = time.time()
    model.learn(total_timesteps=steps, callback=eval_cb, progress_bar=False)
    dt = time.time() - t0

    out = ROOT / "checkpoints" / "rl"
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out / f"{tag}.zip"))
    env.save(str(out / f"{tag}_vecnorm.pkl"))
    print(f"[done] {tag}  {steps} steps in {dt:.1f}s  ({steps/dt:.0f} steps/s)")
    return model, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--config", type=str, default=str(ROOT / "configs" / "ppo.yaml"))
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    tag = args.tag or f"stage{args.stage}_seed{args.seed}"
    model, dt = train_stage(args.stage, args.steps, cfg, args.seed,
                            Path(args.resume) if args.resume else None, tag)

    log = {"stage": args.stage, "steps": args.steps, "seed": args.seed,
           "seconds": round(dt, 1), "tag": tag}
    p = ROOT / "results" / "rl" / f"{tag}_meta.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log))


if __name__ == "__main__":
    main()
