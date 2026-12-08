import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, mujoco
from utils.kinematics import NexArmKinematics
m = mujoco.MjModel.from_xml_path("assets/scene.xml")
d = mujoco.MjData(m); kin = NexArmKinematics(m, d)
OPEN, CLOSE = (-0.030, 0.030), (0.0166, -0.0166)
for _ in range(1500): mujoco.mj_step(m, d)
peg0 = d.body("peg").xpos.copy(); hole = d.body("tube").xpos.copy()
print("peg", np.round(peg0,4), "tube", np.round(hole,4), "hole_top z", round(hole[2]+0.035,4))
def drive(target, steps, jaw):
    d.ctrl[6], d.ctrl[7] = jaw
    for _ in range(steps):
        r = kin.solve(target, d.qpos[:5].copy(), iters=200)
        if r.converged: d.ctrl[:5] = r.q
        mujoco.mj_step(m, d)
    return kin.current_tip().copy()
d.qpos[:5] = [0,0.0331,-0.709,0.6759,0]; d.qpos[6], d.qpos[7] = OPEN
mujoco.mj_forward(m,d)
drive(np.array([peg0[0], peg0[1], 0.085]), 350, OPEN)
for i in range(1500):
    a = OPEN[0] + (CLOSE[0]-OPEN[0])*i/1500
    d.ctrl[6], d.ctrl[7] = a, -a
    mujoco.mj_step(m, d)
p1 = d.body("peg").xpos.copy()
print("grasped at", np.round(p1,4), "jaw", np.round(d.qpos[6:8],4))
t = drive(np.array([peg0[0], peg0[1], 0.150]), 350, CLOSE)
p2 = d.body("peg").xpos.copy(); print("lift  ", np.round(p2,4), "dz", round(1000*(p2[2]-p1[2]),1), "mm")
t = drive(np.array([hole[0], hole[1], 0.150]), 400, CLOSE)
p3 = d.body("peg").xpos.copy(); print("move   ", np.round(p3,4), "drift", round(1000*np.linalg.norm(p3[:2]-hole[:2]),1), "mm")
t = drive(np.array([hole[0], hole[1], 0.105]), 400, CLOSE)
p4 = d.body("peg").xpos.copy(); depth = (hole[2]+0.035) - (p4[2]-0.045)
print("insert ", np.round(p4,4), "peg tip z", round(p4[2]-0.045,4), "depth", round(1000*depth,1), "mm")
print("RESULT:", "PIPELINE OK" if p4[2] < p3[2]-0.02 else "INSERT FAILED")
