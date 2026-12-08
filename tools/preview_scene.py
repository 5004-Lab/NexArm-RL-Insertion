"""Render preview images of the assembled MuJoCo scene."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "scene.xml"
OUT = ROOT / "results" / "figures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", default="overview,closeup,top,wrist")
    ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    print(f"model loaded in {time.time() - t0:.2f}s  nq={model.nq} nu={model.nu}")

    mujoco.mj_resetDataKeyframe(model, data, 0)
    for _ in range(200):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    imgs = []
    cams = [c.strip() for c in args.cams.split(",") if c.strip()]
    for name in cams:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cid < 0:
            print("no camera", name)
            continue
        renderer = mujoco.Renderer(model, args.h, args.w)
        renderer.update_scene(data, camera=name)
        img = renderer.render()
        path = OUT / (args.out if (args.out and len(cams) == 1) else f"scene_{name}.png")
        iio.imwrite(path, img)
        print("wrote", path, img.shape)
        imgs.append(img)
        renderer.close()

    if len(imgs) == 4:
        grid = np.concatenate([
            np.concatenate([imgs[0], imgs[1]], axis=1),
            np.concatenate([imgs[2], imgs[3]], axis=1),
        ], axis=0)
        iio.imwrite(OUT / "scene_4views.png", grid)
        print("wrote", OUT / "scene_4views.png", grid.shape)


if __name__ == "__main__":
    main()
