import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from envs.nexarm_insertion_env import NexArmPegInsertionEnv
from baselines.policies import HeuristicPolicy, RandomPolicy

env = NexArmPegInsertionEnv()
for name, pol in [("heur", HeuristicPolicy()), ("rand", RandomPolicy(seed=3))]:
    succ, steps, ends = 0, [], []
    for i in range(5):
        env.reset(seed=500+i); pol.reset(env)
        for t in range(env.cfg["episode"]["max_steps"]):
            a = pol.act(None, env)
            _, r, term, trunc, info = env.step(a)
            if term or trunc: break
        succ += int(info["success"]); steps.append(t+1)
        ends.append((round(float(info["err_xy"])*1000,2), round(float(info["depth"])*1000,2)))
    print(name, "succ", succ, "/5", "steps", steps, "end(err_mm,depth_mm)", ends)
env.close()
