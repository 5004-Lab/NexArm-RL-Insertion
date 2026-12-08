"""Render an end-to-end rollout (rod lying on the bench -> release in tube)."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, mujoco, imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
from rl.env.nexarm_pick_insert_env import NexArmPickInsertEnv
from baselines.rule_full_task import RuleFullTaskPolicy


class Hud:
    def __init__(self, w, h):
        self.w, self.h = w, h
        try:
            self.font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
        except OSError:
            self.font = ImageFont.load_default()

    def draw(self, img, lines):
        im = Image.fromarray(img).convert("RGBA")
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        d.rectangle([0, 0, self.w, 22 * len(lines) + 10], fill=(10, 18, 30, 190))
        for i, (txt, col) in enumerate(lines):
            d.text((10, 6 + 22 * i), txt, font=self.font, fill=col)
        return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="ppo", choices=["ppo", "rule"])
    ap.add_argument("--ppo", default="checkpoints/rl/ppo_full_best.zip")
    ap.add_argument("--vecnorm", default="checkpoints/rl/vec_normalize.pkl")
    ap.add_argument("--seed", type=int, default=16)
    ap.add_argument("--out", default="results/rl/ppo_end_to_end.mp4")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--scale", type=int, default=2)
    a = ap.parse_args()

    env = NexArmPickInsertEnv(curriculum_stage=4)
    obs, _ = env.reset(seed=a.seed)
    model = vec = None
    if a.policy == "ppo":
        from stable_baselines3 import PPO
        import pickle
        model = PPO.load(a.ppo, device="cpu")
        if Path(a.vecnorm).exists():
            vec = pickle.load(open(a.vecnorm, "rb"))
    rule = RuleFullTaskPolicy() if a.policy == "rule" else None

    r = mujoco.Renderer(env.model, 480 * a.scale, 640 * a.scale)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FIXED; cam.fixedcamid = 2
    hud = Hud(640 * a.scale, 480 * a.scale)
    frames = []; done = False; k = 0; info = {}
    while not done and k < 400:
        if a.policy == "ppo":
            o = vec.normalize_obs(obs[None])[0] if vec is not None else obs
            act, _ = model.predict(o, deterministic=True)
        else:
            act = rule.act(env=env)
        obs, _, term, trunc, info = env.step(act); done = term or trunc; k += 1
        if k % 4 == 0 or done:
            r.update_scene(env.data, camera=cam)
            stage = ("抓取" if not info.get("grasped") else
                     "提起" if not info.get("lifted") else
                     "搬运" if not info.get("carried") else
                     "插入" if not info.get("inserted") else
                     "释放" if not info.get("released") else "完成")
            frames.append(hud.draw(r.render(), [
                (f"{a.policy.upper()}  seed={a.seed}  step={k}  阶段: {stage}", (240, 246, 255)),
                (f"对准误差 {info.get('err_xy',0)*1000:.1f} mm   深度 {info.get('depth',0)*1000:.1f} mm   "
                 f"倾角 {info.get('tilt_deg',0):.1f}°", (200, 210, 225)),
                (("*** 任务成功 ***" if info.get("success") else ""), (240, 180, 90)),
            ]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    iio.mimsave(a.out, frames, fps=15, macro_block_size=1)
    print("wrote", a.out, len(frames), "frames; success =", info.get("success"))
    if a.gif:
        small = [np.asarray(Image.fromarray(f).resize((f.shape[1]//2, f.shape[0]//2))) for f in frames]
        iio.mimsave(str(Path(a.out).with_suffix(".gif")), small, fps=15)


if __name__ == "__main__":
    main()
