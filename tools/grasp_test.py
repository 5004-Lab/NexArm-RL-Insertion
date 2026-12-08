import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, mujoco
from utils.kinematics import NexArmKinematics

m = mujoco.MjModel.from_xml_path("assets/scene.xml")
d = mujoco.MjData(m); kin = NexArmKinematics(m, d)
OPEN, CLOSE = (-0.030, 0.030), (0.0114, -0.0114)
for _ in range(1500): mujoco.mj_step(m, d)
peg0 = d.body("peg").xpos.copy()
print("peg start", np.round(peg0,4), "len 90mm")

def drive(target, steps=250, jaw=OPEN):
    d.ctrl[6], d.ctrl[7] = jaw
    for _ in range(steps):
        r = kin.solve(target, d.qpos[:5].copy(), iters=200)
        if r.converged: d.ctrl[:5] = r.q
        mujoco.mj_step(m, d)

def close_slowly(n=400):
    for i in range(n):
        a = OPEN[0] + (CLOSE[0]-OPEN[0])*i/n
        d.ctrl[6], d.ctrl[7] = a, -a
        mujoco.mj_step(m, d)

for tz in (0.070, 0.075, 0.080):
    d.qpos[:5] = [0, 0.0331, -0.709, 0.6759, 0]
    d.qpos[6], d.qpos[7] = OPEN[0], OPEN[1]
    mujoco.mj_forward(m, d)
    tgt = np.array([peg0[0], peg0[1], tz])
    drive(tgt, 300)
    err = 1000*np.linalg.norm(kin.current_tip()-tgt)
    close_slowly(400)
    p1 = d.body("peg").xpos.copy()
    ok = abs(p1[0]-peg0[0]) < 0.01 and abs(p1[1]-peg0[1]) < 0.01
    print(f"tz={tz:.3f} ik_err={err:.2f}mm | after close peg {np.round(p1,4)} drift={1000*np.linalg.norm(p1[:2]-peg0[:2]):.1f}mm jaw={np.round(d.qpos[6:8],4)}")
    drive(tgt + np.array([0,0,0.05]), 350, jaw=CLOSE)
    p2 = d.body("peg").xpos.copy()
    print(f"    after lift: peg {np.round(p2,4)} dz={1000*(p2[2]-p1[2]):.1f}mm -> {'GRASPED' if p2[2]-p1[2] > 0.03 else 'FAILED'}")
