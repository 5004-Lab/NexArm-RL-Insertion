import imageio.v2 as iio
frames = iio.mimread("results/figures/motion_test.gif")
iio.mimsave("results/videos/motion_test.mp4", frames, fps=10, macro_block_size=1)
print("mp4 ok", len(frames))
