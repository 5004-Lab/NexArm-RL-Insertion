"""Dual-view end-to-end PPO video over three different 220-degree layouts.

Picks three test seeds that exercise (a) a right-to-left traverse, (b) a
left-to-right traverse and (c) a wide >150 deg swing, replays each episode
entirely from the neutral HOME pose with the PPO network only, and stitches
two synchronised cameras (3/4 overview + top-down) into one MP4/GIF with a
bilingual HUD.

    python tools/render_dual_240.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stable_baselines3 import PPO  # noqa: E402
from rl.env.nexarm_pick_insert_env import NexArmPickInsertEnv  # noqa: E402

W, H = 640, 480
CKPT = ROOT / "checkpoints" / "rl" / "ppo_full_240_best.zip"


def font(size=15):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
    except OSError:
        return ImageFont.load_default()


def pick_seeds():
    """Choose three seeds by the peg->tube bearing change."""
    env = NexArmPickInsertEnv(curriculum_stage=4)
    cands = []
    for s in range(8000, 8050):
        env.reset(seed=s)
        a = np.degrees(np.arctan2(env.get_peg_tip()[1], env.get_peg_tip()[0]))
        b = np.degrees(np.arctan2(env.hole_center[1], env.hole_center[0]))
        cands.append((s, a, b, b - a))
    right2left = min(cands, key=lambda c: abs(c[3] - -120))
    left2right = min(cands, key=lambda c: abs(c[3] - 120))
    wide = min(cands, key=lambda c: abs(abs(c[3]) - 175))
    return [(right2left, "右→左 / right-to-left"),
            (left2right, "左→右 / left-to-right"),
            (wide, "大跨度跨区 / wide swing")]


def main():
    model = PPO.load(str(CKPT), device="cpu")
    env = NexArmPickInsertEnv(curriculum_stage=4)
    r_over = None
    r_top = None
    try:
        import mujoco
        from mujoco import Renderer
        r_over = Renderer(env.model, H, W)
        r_top = Renderer(env.model, H, W)
        cam_o = mujoco.MjvCamera(); cam_o.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam_o.fixedcamid = env.model.camera("overview").id
        cam_t = mujoco.MjvCamera(); cam_t.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam_t.fixedcamid = env.model.camera("wrist").id
    except Exception as e:  # pragma: no cover
        print("renderer unavailable:", e)
        return

    fnt = font(15)
    frames = []
    for (seed, az_peg, az_tube, delta), label in pick_seeds():
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _r, term, trunc, info = env.step(a)
            done = term or trunc
            r_over.update_scene(env.data, camera=cam_o)
            r_top.update_scene(env.data, camera=cam_t)
            top = np.asarray(r_over.render())
            bot = np.asarray(r_top.render())
            canvas = np.zeros((H * 2, W, 3), dtype=np.uint8)
            canvas[:H] = top
            canvas[H:] = bot
            img = Image.fromarray(canvas)
            d = ImageDraw.Draw(img, "RGBA")
            d.rectangle([0, 0, W, 54], fill=(13, 27, 42, 215))
            stage = ("抓取" if not info.get("grasped") else
                     "提起" if not info.get("lifted") else
                     "搬运" if not info.get("carried") else
                     "插入" if not info.get("inserted") else "释放")
            d.text((10, 6), f"{label}  seed={seed}", font=fnt, fill=(255, 255, 255))
            d.text((10, 27),
                   f"step {info.get('steps', 0):3d}  stage {stage}  "
                   f"err {info.get('err_xy', 0)*1000:5.1f} mm  "
                   f"depth {info.get('depth', 0)*1000:4.1f} mm  "
                   f"tilt {info.get('tilt_deg', 0):4.1f} deg",
                   font=fnt, fill=(200, 220, 240))
            if info.get("success"):
                d.rectangle([W - 92, 4, W - 8, 26], fill=(46, 139, 87, 235))
                d.text((W - 84, 7), "SUCCESS", font=fnt, fill=(255, 255, 255))
            frames.append(np.asarray(img))

    out_mp4 = ROOT / "results" / "videos" / "ppo_end_to_end_240.mp4"
    out_gif = ROOT / "results" / "videos" / "ppo_end_to_end_240.gif"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if frames:
        iio.mimsave(out_mp4, frames, fps=12, macro_block_size=1)
        step = max(1, len(frames) // 120)
        iio.mimsave(out_gif, frames[::step], fps=10)
    print(f"saved {out_mp4.name} ({len(frames)} frames) and {out_gif.name}")


if __name__ == "__main__":
    main()
