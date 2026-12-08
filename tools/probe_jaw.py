import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path("assets/scene.xml")
d = mujoco.MjData(m)
q = np.array([0.0, 0.0331, -0.709, 0.6759, 0.0])
d.qpos[:5] = q
d.qpos[5] = 0.0
d.qpos[6], d.qpos[7] = 0.0114, -0.0114
mujoco.mj_kinematics(m, d)

B = mujoco.mjtObj.mjOBJ_BODY
G = mujoco.mjtObj.mjOBJ_GEOM


def bid(name):
    return mujoco.mj_name2id(m, B, name)


for name in ["gripper_link", "right_jaw_link", "left_jaw_link", "peg"]:
    b = bid(name)
    print(f"{name:16s} world_pos={np.round(d.xpos[b], 4)}")

print("--- geoms per body (world pos / local pos / size) ---")
for name in ["gripper_link", "right_jaw_link", "left_jaw_link", "peg"]:
    b = bid(name)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b:
            continue
        print(f"{name:16s} geom {mujoco.mj_id2name(m, G, g)!s:18s} type={m.geom_type[g]} "
              f"world={np.round(d.geom_xpos[g], 4)} local={np.round(m.geom_pos[g], 4)} "
              f"size={np.round(m.geom_size[g], 4)}")

print("--- mesh local vertex extents (body frame) ---")
for name in ["gripper_link", "right_jaw_link", "left_jaw_link"]:
    b = bid(name)
    g = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b][0]
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
        continue
    mid = m.geom_dataid[g]
    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    v = m.mesh_vert[a:a + n]
    print(f"{name:16s} x[{v[:,0].min():+.4f},{v[:,0].max():+.4f}] "
          f"y[{v[:,1].min():+.4f},{v[:,1].max():+.4f}] "
          f"z[{v[:,2].min():+.4f},{v[:,2].max():+.4f}]")
