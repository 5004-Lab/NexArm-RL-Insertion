"""Live MuJoCo viewer playing the trained PPO policy end to end."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import mujoco
import mujoco.viewer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stable_baselines3 import PPO
from rl.env.nexarm_pick_insert_env import NexArmPickInsertEnv

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=8007)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--policy", default=str(ROOT / "checkpoints" / "rl" / "ppo_full_240_best.zip"))
    args = ap.parse_args()

    env = NexArmPickInsertEnv(curriculum_stage=4)
    obs, _ = env.reset(seed=args.seed)
    model = PPO.load(args.policy, device="cpu")
    print("seed", args.seed, "policy", Path(args.policy).name, flush=True)

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        cam = viewer.cam
        cam.distance = 1.05
        cam.lookat[:] = [0.22, 0.0, 0.10]
        cam.azimuth = 145.0
        cam.elevation = -26.0
        viewer.sync()
        ep = 0
        while viewer.is_running():
            obs, _ = env.reset(seed=args.seed + ep)
            done = False
            step = 0
            while viewer.is_running() and not done:
                a, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(a)
                done = term or trunc
                step += 1
                viewer.sync()
                time.sleep(0.02 / max(args.speed, 1e-3))
            ep += 1
            print(f"episode {ep}: success={info.get('success')} steps={step} "
                  f"depth={info.get('depth', 0)*1000:.1f}mm err={info.get('err_xy', 0)*1000:.1f}mm",
                  flush=True)
            time.sleep(1.0)


if __name__ == "__main__":
    main()
