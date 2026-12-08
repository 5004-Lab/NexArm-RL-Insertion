import sys, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from envs.nexarm_insertion_env import NexArmPegInsertionEnv
env = NexArmPegInsertionEnv()
t0 = time.time()
for i in range(3):
    obs, info = env.reset(seed=100+i)
    tip = env.get_peg_tip(); hole = env.get_hole_center()
    print(f"reset{i}: peg_tip={np.round(tip,4)} hole={np.round(hole,4)} err={1000*np.linalg.norm(hole[:2]-tip[:2]):.1f}mm "
          f"tilt={np.degrees(env._tilt()):.1f}deg obs={obs.shape}")
print("reset time", round(time.time()-t0,1), "s for 3 resets")
obs, _, _, _, _ = env.step(0)
print("step ok, obs", obs.shape)
