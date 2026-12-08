import numpy as np, imageio.v2 as iio
names = ["scene_overview", "scene_closeup", "scene_top", "scene_wrist"]
imgs = [iio.imread(f"results/figures/{n}.png")[:, :, :3] for n in names]
h, w = imgs[0].shape[:2]
top = np.concatenate([imgs[0], imgs[1]], axis=1)
bot = np.concatenate([imgs[2], imgs[3]], axis=1)
grid = np.concatenate([top, bot], axis=0)
gap = 8
H, W = grid.shape[:2]
canvas = np.full((H + gap, W + gap, 3), 255, np.uint8)
canvas[:H, :W] = grid
iio.imwrite("results/figures/scene_4views.png", canvas)
print("grid", canvas.shape)
