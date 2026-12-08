"""Render a 6-panel sequence of the PPO end-to-end execution."""
import sys
from pathlib import Path
import numpy as np
import mujoco
import imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_baselines3 import PPO
from rl.env.nexarm_pick_insert_env import NexArmPickInsertEnv

SEED = 8007
ROOT = Path(__file__).resolve().parents[1]
env = NexArmPickInsertEnv(curriculum_stage=4)
obs, _ = env.reset(seed=SEED)
model = PPO.load(str(ROOT / "checkpoints" / "rl" / "ppo_full_best.zip"), device="cpu")
renderer = mujoco.Renderer(env.model, 540, 720)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
cam.fixedcamid = 0

def shot(tag, step=0):
    renderer.update_scene(env.data, camera=cam)
    img = renderer.render().copy()
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 21)
    except OSError:
        font = ImageFont.load_default()
    info = env._info
    txt = (f"{tag}  step {step}  depth {info.get('depth', 0)*1000:5.1f} mm  "
           f"err {info.get('err_xy', 0)*1000:5.1f} mm  tilt {info.get('tilt_deg', 0):4.1f} deg  "
           f"contacts {info.get('n_jaw_contacts', 0)}")
    d.rectangle([0, 0, 720, 30], fill=(15, 25, 45))
    d.text((8, 4), txt, fill=(240, 240, 240), font=font)
    return im

frames, want = [], [("初始：home", 0)]
prev = {k: False for k in ("grasped", "lifted", "carried", "inserted", "released")}
labels = {"grasped": "抓取成功", "lifted": "提离桌面", "carried": "搬运到孔上方",
          "inserted": "插入完成", "released": "松爪释放"}
frames.append(shot("1. 初始：圆柱平放桌面", 0))
done, k = False, 0
while not done and len(frames) < 6:
    a, _ = model.predict(obs, deterministic=True)
    obs, r, term, trunc, info = env.step(a)
    k += 1
    done = term or trunc
    for key in ("grasped", "lifted", "carried", "inserted", "released"):
        if info.get(key) and not prev[key] and len(frames) < 6:
            prev[key] = True
            frames.append(shot(f"{len(frames)+1}. {labels[key]}", k))
while len(frames) < 6:
    frames.append(shot(f"{len(frames)+1}. 最终状态", k))

w, h = frames[0].size
sheet = Image.new("RGB", (w * 3, h * 2), (255, 255, 255))
for i, f in enumerate(frames[:6]):
    sheet.paste(f, ((i % 3) * w, (i // 3) * h))
sheet.save(ROOT / "results" / "rl" / "ppo_sequence.png")
sheet.save(ROOT.parent / "ppo_sequence.png")
print("success =", info.get("success"), "frames", len(frames))
print("wrote results/rl/ppo_sequence.png")
