import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, mujoco
from utils.kinematics import NexArmKinematics
m = mujoco.MjModel.from_xml_path("assets/scene.xml")
d = mujoco.MjData(m); kin = NexArmKinematics(m, d)
OPEN, CLOSE = (-0.030, 0.030), (0.0166, -0.0166)
for _ in range(1500): mujoco.mj_step(m, d)
peg0 = d.body("peg").xpos.copy()
def drive(target, steps, jaw):
    d.ctrl[6], d.ctrl[7] = jaw
    for _ in range(steps):
        r = kin.solve(target, d.qpos[:5].copy(), iters=200)
        if r.converged: d.ctrl[:5] = r.q
        mujoco.mj_step(m, d)
for tz in (0.085,):
    d.qpos[:5] = [0,0.0331,-0.709,0.6759,0]; d.qpos[6], d.qpos[7] = OPEN
    mujoco.mj_forward(m,d)
    tgt = np.array([peg0[0], peg0[1], tz]); drive(tgt, 350, OPEN)
    print("approach err", round(1000*np.linalg.norm(kin.current_tip()-tgt),2), "mm")
    for i in range(5000):
        a = OPEN[0] + (CLOSE[0]-OPEN[0])*i/5000
        d.ctrl[6], d.ctrl[7] = a, -a
        mujoco.mj_step(m, d)
        if i % 1000 == 0:
            print(f"  close {i}: jaw={np.round(d.qpos[6:8],4)} pegxy={np.round(d.body('peg').xpos[:2],4)}")
    p1 = d.body("peg").xpos.copy()
    print(f"close done: drift={1000*np.linalg.norm(p1[:2]-peg0[:2]):.1f}mm jaw={np.round(d.qpos[6:8],4)}")
    drive(tgt + np.array([0,0,0.05]), 400, CLOSE)
    p2 = d.body("peg").xpos.copy()
    print(f"lift: dz={1000*(p2[2]-p1[2]):.1f}mm -> {'GRASPED' if p2[2]-p1[2]>0.03 else 'FAILED'}  peg={np.round(p2,4)}")
