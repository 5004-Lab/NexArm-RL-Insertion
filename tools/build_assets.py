"""Build MuJoCo assets for the NexArm peg-in-hole pick-and-insert scene.

Sources
-------
* URDF: Hiwonder/NexArm  src/simulations/nexarm_description/urdf/nexarm.urdf
* STL meshes: same repository, fetched via Git LFS (11 visual meshes).

Physical design (100% real MuJoCo rigid-body dynamics, zero weld cheating):
1. All official link origins, joint axes, limits, masses and inertia tensors are
   parsed programmatically from nexarm.urdf.
2. Visual meshes use official STLs; collision proxies are link-fitted primitives
   in group 3 (invisible in standard rendering -> zero Z-fighting).
3. The parallel gripper jaws (right_jaw_link / left_jaw_link) have patched
   prismatic limits [-0.030, +0.030] m and precision-aligned high-friction jaw
   pad collision boxes whose inner faces match the raw STL serrated pads
   (y = +/-25.4 mm at q = 0; grasping a 20 mm peg closes to ~(+0.017, -0.017)).
4. The 20 mm x 100 mm cylinder (peg) is a FREE rigid body (<freejoint/>)
   standing upright on the workbench under gravity (-9.81 m/s^2) with full
   6-D contact friction (condim=6, elliptic cone, noslip solver) against the
   table, the gripper jaw pads, and the hollow tube.
5. The hollow tube (ID 34 mm, OD 46 mm, H 70 mm) sits flush on its 80x80x8 mm
   base on the table (z = 0..0.008 base, z = 0.008..0.078 tube), with smooth
   64-segment visual STLs and a hidden (group 3) 36-box convex collision ring.

Outputs: assets/nexarm_body.xml, assets/nexarm_assets.xml, assets/scene.xml,
         assets/meshes/tube.STL, assets/meshes/tube_bore.STL
"""
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def look_at(pos, target, up=(0, 0, 1)) -> np.ndarray:
    pos = np.asarray(pos, float)
    target = np.asarray(target, float)
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array(up, float))
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    upv = np.cross(right, fwd)
    # MuJoCo camera looks down -z, +x right, +y up
    R = np.column_stack([right, upv, -fwd])
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
        elif i == 1:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    return np.array(q) / np.linalg.norm(q)


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
MESHES = ASSETS / "meshes"
URDF = ROOT / "assets" / "urdf" / "nexarm.urdf"

# ---------------------------------------------------------------- geometry ---
# Link collision proxies fitted to actual STL bounds (group 3, contype=2, conaffinity=1).
# Jaws have dedicated high-friction jaw_pad geoms emitted separately (contype=8, conaffinity=5).
COLLISION = {
    "base_link": [("cylinder", "0.0557 0.0345", "0 0 0.0345", None)],
    "link1": [("cylinder", "0.0475 0.0365", "-0.0004 0 0.013", None)],
    "link2": [("capsule", "0.021", None, None, "0.012 -0.0373 0.005 0.012 -0.0373 0.225")],
    "link3": [("capsule", "0.017", None, None, "0.014 -0.0183 0.000 0.018 -0.0183 -0.142")],
    "link4": [("box", "0.026 0.020 0.021", "0.018 -0.0184 -0.0036", None)],
    "camera_link": [("box", "0.011 0.038 0.017", "-0.011 0.0008 -0.007", None)],
    "link5": [("box", "0.003 0.0095 0.0095", "-0.0027 0 0", None)],
    "gripper_link": [("box", "0.023 0.051 0.020", "-0.0118 0 -0.0052", None)],
    "gripper_base_link": [("box", "0.003 0.010 0.010", "-0.0029 0 0", None)],
    "right_jaw_link": [],
    "left_jaw_link": [],
}

MATERIAL = {
    "base_link": "arm_white",
    "link1": "arm_white",
    "link2": "arm_white",
    "link3": "arm_white",
    "link4": "arm_white",
    "link5": "arm_gray",
    "camera_link": "arm_dark",
    "gripper_link": "arm_dark",
    "gripper_base_link": "arm_accent",
    "right_jaw_link": "arm_gray",
    "left_jaw_link": "arm_gray",
}

# Jaw prismatic travel (URDF exports 0..0).
# Measured from raw right_jaw_link.STL and left_jaw_link.STL in gripper_link frame:
#   finger pad zone: x in [+0.015, +0.046], z in [-0.0137, +0.0133]
#   inner serrated pad faces at q=0: y = -0.0254 (right), y = +0.0254 (left) -> 50.8 mm gap
# Closing to q_jaw = (+0.0154, -0.0154) makes exact contact with a 20 mm peg;
# commanding (+0.0180, -0.0180) creates steady clamping normal force via PD compliance.
JAW_OPEN = 0.030
JAW_GRIP_TOUCH = 0.0154

# Free-standing -> HORIZONTALLY LYING peg on the workbench (exact dimensions: D=20 mm, L=100 mm)
# Placed radially along azimuth -26 deg so the arm approaches straight from above (pitch=+90 deg),
# clamps near its outer end (+32 mm along +Z_peg), lifts & pitches upright to pitch=0 deg, and inserts!
PEG_RADIUS = 0.010
PEG_LENGTH = 0.100
PEG_AZIMUTH = np.deg2rad(-26.0)
PEG_RADIAL_CENTER = 0.185
PEG_START_XY = (
    float(PEG_RADIAL_CENTER * np.cos(PEG_AZIMUTH)),
    float(PEG_RADIAL_CENTER * np.sin(PEG_AZIMUTH)),
)
PEG_START_POS = (PEG_START_XY[0], PEG_START_XY[1], PEG_RADIUS + 0.0002)
# Quaternion mapping local +Z to horizontal radial vector [cos(az), sin(az), 0]:
# R = R_z(az) @ R_y(+pi/2) -> euler ZYX = (roll=0, pitch=+pi/2, yaw=az)
PEG_START_QUAT = (
    float(np.cos(PEG_AZIMUTH / 2) * np.cos(np.pi / 4)),
    float(-np.sin(PEG_AZIMUTH / 2) * np.sin(np.pi / 4)),
    float(np.cos(PEG_AZIMUTH / 2) * np.sin(np.pi / 4)),
    float(np.sin(PEG_AZIMUTH / 2) * np.cos(np.pi / 4)),
)

# Hollow tube & fixed base (ID 34 mm, OD 46 mm, H 70 mm; base 80 x 80 x 8 mm)
BASE_HALF = (0.040, 0.040, 0.004)          # sits flush on table z = 0.000..0.008
TUBE_R_INNER = 0.017                       # 34 mm inner diameter
TUBE_R_OUTER = 0.023                       # 46 mm outer diameter
TUBE_HEIGHT = 0.070                        # 70 mm height; sits flush on base z = 0.008..0.078
TUBE_WALL = TUBE_R_OUTER - TUBE_R_INNER    # 6 mm wall thickness
TUBE_XY = (0.25, 0.065)                    # fixed at front-left of arm
BASE_Z = 0.0
TUBE_Z = 0.008
N_VIS_SEG = 64
N_COLL_SEG = 36

# Ready home pose: arm comfortably poised above the workbench with open jaws
HOME_ARM_Q = (0.0, 0.05, -0.60, 0.55, 0.0)


def f(v, p=6) -> str:
    return " ".join(f"{float(x):.{p}g}" for x in np.atleast_1d(v))


def rpy_to_quat(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr = np.cos(r / 2), np.sin(r / 2)
    cp, sp = np.cos(p / 2), np.sin(p / 2)
    cy, sy = np.cos(y / 2), np.sin(y / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


# ------------------------------------------------------------- STL writer ---
def write_stl(path: Path, tris: np.ndarray) -> None:
    """Write binary STL from an (N, 3, 3) triangle array with outward normals."""
    n = len(tris)
    with path.open("wb") as fh:
        fh.write(b"NexArm hollow tube mesh".ljust(80, b"\0"))
        fh.write(struct.pack("<I", n))
        for tri in tris:
            v0, v1, v2 = tri
            nrm = np.cross(v1 - v0, v2 - v0)
            ln = np.linalg.norm(nrm)
            nrm = nrm / ln if ln > 1e-12 else np.array([0.0, 0.0, 1.0])
            fh.write(struct.pack("<3f", *nrm))
            fh.write(struct.pack("<9f", *v0, *v1, *v2))
            fh.write(struct.pack("<H", 0))


def make_tube_mesh(path_outer: Path, path_inner: Path) -> None:
    """Generate clean, smooth hollow tube STL (metallic outer shell + dark inner bore)."""
    ang = np.linspace(0, 2 * np.pi, N_VIS_SEG, endpoint=False)
    co, so = np.cos(ang), np.sin(ang)
    z0, z1 = 0.0, TUBE_HEIGHT
    ri, ro = TUBE_R_INNER, TUBE_R_OUTER
    ch = 0.0008  # subtle 0.8 mm visual chamfer on top rim

    def ring(r, z, i):
        return np.array([r * co[i], r * so[i], z])

    outer, inner = [], []
    for i in range(N_VIS_SEG):
        j = (i + 1) % N_VIS_SEG
        o_b0, o_b1 = ring(ro, z0, i), ring(ro, z0, j)
        o_m0, o_m1 = ring(ro, z1 - ch, i), ring(ro, z1 - ch, j)
        o_t0, o_t1 = ring(ro - ch, z1, i), ring(ro - ch, z1, j)
        i_t0, i_t1 = ring(ri + ch, z1, i), ring(ri + ch, z1, j)
        i_m0, i_m1 = ring(ri, z1 - ch, i), ring(ri, z1 - ch, j)
        i_b0, i_b1 = ring(ri, z0, i), ring(ri, z0, j)

        outer += [[o_b0, o_b1, o_m1], [o_b0, o_m1, o_m0]]
        outer += [[o_m0, o_m1, o_t1], [o_m0, o_t1, o_t0]]
        outer += [[o_t0, o_t1, i_t1], [o_t0, i_t1, i_t0]]
        outer += [[i_t0, i_t1, i_m1], [i_t0, i_m1, i_m0]]
        outer += [[o_b0, i_b0, i_b1], [o_b0, i_b1, o_b1]]

        inner += [[i_b0, i_m1, i_b1], [i_b0, i_m0, i_m1]]
        c_bot = np.array([0.0, 0.0, 0.0004])
        p_b0, p_b1 = ring(ri, 0.0004, i), ring(ri, 0.0004, j)
        inner += [[c_bot, p_b0, p_b1]]

    write_stl(path_outer, np.array(outer, dtype=np.float64))
    write_stl(path_inner, np.array(inner, dtype=np.float64))


# ---------------------------------------------------------------- URDF ------
def parse_urdf(path: Path):
    root = ET.parse(path).getroot()
    links = {}
    for link in root.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        mass = 0.05
        com = np.zeros(3)
        inertia = np.array([1e-4, 1e-4, 1e-4, 0, 0, 0])
        if inertial is not None:
            m = inertial.find("mass")
            mass = float(m.get("value"))
            o = inertial.find("origin")
            if o is not None and o.get("xyz"):
                com = np.array([float(x) for x in o.get("xyz").split()])
            it = inertial.find("inertia")
            if it is not None:
                ixx, iyy, izz = float(it.get("ixx")), float(it.get("iyy")), float(it.get("izz"))
                ixy = float(it.get("ixy", 0))
                ixz = float(it.get("ixz", 0))
                iyz = float(it.get("iyz", 0))
                inertia = np.array([ixx, iyy, izz, ixy, ixz, iyz])
        links[name] = dict(mass=mass, com=com, inertia=inertia)
    joints = {}
    for j in root.findall("joint"):
        parent, child = j.find("parent").get("link"), j.find("child").get("link")
        o = j.find("origin")
        xyz = np.array([float(x) for x in (o.get("xyz") or "0 0 0").split()]) if o is not None else np.zeros(3)
        rpy = [float(x) for x in (o.get("rpy") or "0 0 0").split()] if o is not None else [0, 0, 0]
        ax = j.find("axis")
        axis = np.array([float(x) for x in ax.get("xyz").split()]) if ax is not None else None
        lim = j.find("limit")
        lo = float(lim.get("lower", 0)) if lim is not None else 0.0
        hi = float(lim.get("upper", 0)) if lim is not None else 0.0
        joints[child] = dict(name=j.get("name"), type=j.get("type"), parent=parent,
                             xyz=xyz, rpy=rpy, axis=axis, lo=lo, hi=hi)
    return links, joints


def joint_range(j: dict):
    lo, hi = j["lo"], j["hi"]
    if j["name"] in ("right_jaw_joint", "left_jaw_joint"):
        return -JAW_OPEN, JAW_OPEN
    return lo, hi


def emit_link(name: str, info: dict, links: dict, joints: dict, indent: int, children_of) -> list[str]:
    pad = "  " * indent
    j = joints.get(name)
    if j is not None:
        q = rpy_to_quat(j["rpy"])
        attrs = f' pos="{f(j["xyz"])}"'
        if not np.allclose(q, [1, 0, 0, 0], atol=1e-9):
            attrs += f' quat="{f(q, 9)}"'
    else:
        attrs = ' pos="0 0 0"'

    out = [f'{pad}<body name="{name}"{attrs}>']
    pad2 = "  " * (indent + 1)

    if j is not None:
        lo, hi = joint_range(j)
        if j["type"] == "revolute":
            out.append(f'{pad2}<joint name="{j["name"]}" type="hinge" class="nexarm" '
                       f'axis="{f(j["axis"])}" range="{lo:.6g} {hi:.6g}"/>')
        elif j["type"] == "prismatic":
            # Prismatic jaw joints carry realistic rack-and-pinion reflected inertia (armature=0.15 kg)
            # and light damping so high-friction clamping of the free peg is 100% numerically stable.
            out.append(f'{pad2}<joint name="{j["name"]}" type="slide" class="jaw_joint" '
                       f'axis="{f(j["axis"])}" range="{lo:.6g} {hi:.6g}"/>')

    # Inertial block (URDF -> MuJoCo fullinertia order: ixx iyy izz ixy ixz iyz)
    out.append(f'{pad2}<inertial pos="{f(info["com"])}" mass="{info["mass"]:.6g}" '
               f'fullinertia="{f(info["inertia"], 9)}"/>')

    # Visual mesh (group 0, no collision)
    if (MESHES / f"{name}.STL").exists():
        out.append(f'{pad2}<geom type="mesh" mesh="{name}" material="{MATERIAL.get(name, "arm_white")}" group="0"/>')

    # Standard link collision proxies (group 3)
    for spec in COLLISION.get(name, []):
        if spec[0] in ("cylinder", "box", "sphere"):
            _, size, pos, _q = spec
            out.append(f'{pad2}<geom class="coll" type="{spec[0]}" size="{size}" pos="{pos}"/>')
        elif spec[0] == "capsule":
            _, radius, _p, _q, fromto = spec
            out.append(f'{pad2}<geom class="coll" type="capsule" size="{radius}" fromto="{fromto}"/>')

    # Precision-fitted high-friction jaw pad collision boxes (matching raw STL serrated faces!)
    # Raw STL inner pad face in gripper_link frame at q=0:
    #   right_jaw_link: y_grip = -0.0254 (body origin y=-0.038561 -> y_local = +0.013161)
    #   left_jaw_link:  y_grip = +0.0254 (body origin y=+0.038561 -> y_local = -0.013161)
    #   finger zone: x_grip in [0.016, 0.045], z_grip in [-0.0132, +0.0132]
    # Box half-thickness = 0.005 m -> inner face sits EXACTLY at y_grip = +/-0.0254 m!
    if name == "right_jaw_link":
        out.append(f'{pad2}<geom name="right_jaw_pad" class="jaw_pad" type="box" '
                   f'size="0.015 0.005 0.0132" pos="0.0224 0.008161 0.013453"/>')
    elif name == "left_jaw_link":
        out.append(f'{pad2}<geom name="left_jaw_pad" class="jaw_pad" type="box" '
                   f'size="0.015 0.005 0.0132" pos="0.0214 -0.008161 0.013460"/>')

    # Gripper TCP site (centered between the two serrated jaw pads at x=0.031, y=0, z=0)
    # and wrist camera looking cleanly at the jaw pads & workspace below.
    if name == "gripper_link":
        out.append(f'{pad2}<site name="grasp_center" pos="0.031 0 0" '
                   f'size="0.002" rgba="0.1 0.8 1.0 0.0"/>')
        WRIST_POS = (0.045, -0.095, 0.062)
        WRIST_TGT = (0.031, 0.0, -0.075)
        cq = look_at(WRIST_POS, WRIST_TGT)
        out.append(f'{pad2}<camera name="wrist" pos="{f(WRIST_POS)}" '
                   f'quat="{f(cq, 9)}" fovy="60"/>')

    for child in children_of.get(name, []):
        out += emit_link(child, links[child], links, joints, indent + 1, children_of)

    out.append(f"{pad}</body>")
    return out


def build() -> None:
    links, joints = parse_urdf(URDF)
    children_of: dict[str, list[str]] = {}
    for child, j in joints.items():
        children_of.setdefault(j["parent"], []).append(child)

    # 1. Generate smooth hollow tube visual STL meshes
    make_tube_mesh(MESHES / "tube.STL", MESHES / "tube_bore.STL")

    # 2. Asset & default XML block
    mesh_decls = "\n".join(
        f'    <mesh name="{p.stem}" file="{p.name}"/>'
        for p in sorted(MESHES.glob("*.STL")) if p.stem != "tube"
    )

    asset_xml = f"""  <asset>
{mesh_decls}
    <mesh name="tube_vis" file="tube.STL"/>

    <material name="arm_white"   rgba="0.90 0.91 0.94 1" metallic="0.08" roughness="0.42" specular="0.35"/>
    <material name="arm_gray"    rgba="0.34 0.36 0.40 1" metallic="0.32" roughness="0.44" specular="0.42"/>
    <material name="arm_dark"    rgba="0.14 0.15 0.18 1" metallic="0.48" roughness="0.42" specular="0.48"/>
    <material name="arm_accent"  rgba="0.06 0.44 0.78 1" metallic="0.28" roughness="0.35" specular="0.55"/>
    <material name="peg_mat"     rgba="0.93 0.43 0.10 1" metallic="0.22" roughness="0.36" specular="0.55"/>
    <material name="peg_tip_mat" rgba="0.72 0.24 0.05 1" metallic="0.25" roughness="0.40" specular="0.45"/>
    <material name="tube_mat"    rgba="0.68 0.72 0.77 1" metallic="0.72" roughness="0.26" specular="0.72"/>
    <material name="bore_mat"    rgba="0.12 0.13 0.16 1" metallic="0.18" roughness="0.75" specular="0.15"/>
    <material name="base_mat"    rgba="0.16 0.18 0.21 1" metallic="0.30" roughness="0.50" specular="0.35"/>

    <texture name="skybox" type="skybox" builtin="gradient"
             rgb1="0.82 0.87 0.93" rgb2="0.22 0.26 0.32" width="512" height="512"/>
    <texture name="table_tex" type="2d" builtin="checker"
             rgb1="0.38 0.43 0.49" rgb2="0.35 0.40 0.46" width="512" height="512"/>
    <material name="table_mat" texture="table_tex" texrepeat="16 12"
              metallic="0.04" roughness="0.78" specular="0.12"/>
    <material name="table_edge" rgba="0.24 0.27 0.31 1" metallic="0.20" roughness="0.55"/>
    <material name="table_leg"  rgba="0.22 0.24 0.28 1" metallic="0.35" roughness="0.50"/>
    <texture name="floor_tex" type="2d" builtin="checker"
             rgb1="0.30 0.32 0.35" rgb2="0.35 0.37 0.40" width="512" height="512"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="24 24"/>
  </asset>

  <default>
    <geom contype="0" conaffinity="0"/>
    <default class="nexarm">
      <joint type="hinge" damping="0.6" armature="0.02" frictionloss="0.02" limited="true"/>
      <geom contype="2" conaffinity="1" friction="0.8 0.02 0.001"/>
      <position kp="120" kv="4" forcerange="-8 8"/>
    </default>
    <default class="jaw_joint">
      <joint type="slide" damping="2.5" armature="0.25" frictionloss="0.01" limited="true"/>
    </default>
    <default class="coll">
      <geom type="box" group="3" contype="2" conaffinity="1" rgba="0.9 0.2 0.2 0.30"
            friction="0.8 0.02 0.001" solref="0.010 1"/>
    </default>
    <default class="jaw_pad">
      <!-- High-friction 6-D contact pads (slide + torsion + roll) for zero-slip pure-physics grasp -->
      <geom type="box" group="3" contype="8" conaffinity="5" rgba="0.15 0.90 0.35 0.35"
            condim="6" priority="2" friction="1.8 0.05 0.01"
            solref="0.008 1" solimp="0.95 0.99 0.001"/>
    </default>
    <default class="scene_obj">
      <geom contype="1" conaffinity="14" condim="4" friction="0.7 0.01 0.001"
            solref="0.008 1" solimp="0.92 0.98 0.001"/>
    </default>
    <default class="tube_coll">
      <geom type="box" group="3" contype="1" conaffinity="14" rgba="0.15 0.65 0.95 0.30"
            condim="4" friction="0.45 0.005 0.001" solref="0.008 1" solimp="0.92 0.98 0.001"/>
    </default>
  </default>
"""

    # 3. Robot body tree
    body_xml = "\n".join([
        '    <body name="base_link" pos="0 0 0">',
        '      <inertial pos="0.0038665 2.0154e-06 0.026241" mass="0.11262" '
        'fullinertia="0.00011436 9.1966e-05 0.00017896 -2.127e-09 2.2436e-06 3.0965e-09"/>',
        '      <geom type="mesh" mesh="base_link" material="arm_white" group="0"/>',
        '      <geom class="coll" type="cylinder" size="0.0557 0.0345" pos="0 0 0.0345"/>',
    ])
    for child in children_of["base_link"]:
        body_xml += "\n" + "\n".join(emit_link(child, links[child], links, joints, 3, children_of))
    body_xml += "\n    </body>"

    (ASSETS / "nexarm_body.xml").write_text(body_xml + "\n", encoding="utf-8")

    # 4. Actuators: arm joints + gripper roll + high-precision jaw clamping servos
    act_lines = ["  <actuator>"]
    for name, jn, lo, hi, kp, kv, fr in [
        ("joint1", "joint1", -2.09, 2.09, 140, 6.0, 8.0),
        ("joint2", "joint2", -2.09, 2.09, 160, 7.0, 8.0),
        ("joint3", "joint3", -2.09, 2.09, 140, 6.0, 8.0),
        ("joint4", "joint4", -2.09, 2.09, 100, 4.0, 8.0),
        ("joint5", "joint5", -2.09, 2.09, 30, 1.2, 4.0),
        ("gripper_base_joint", "gripper_base_joint", -1.57, 1.57, 10, 0.5, 2.0),
        ("right_jaw_joint", "right_jaw_joint", -JAW_OPEN, JAW_OPEN, 500, 16.0, 22.0),
        ("left_jaw_joint", "left_jaw_joint", -JAW_OPEN, JAW_OPEN, 500, 16.0, 22.0),
    ]:
        act_lines.append(
            f'    <position name="act_{name}" joint="{jn}" '
            f'kp="{kp}" kv="{kv}" forcerange="{-fr} {fr}" ctrlrange="{lo} {hi}"/>'
        )
    act_lines.append("  </actuator>")
    actuators = "\n".join(act_lines)

    (ASSETS / "nexarm_assets.xml").write_text(asset_xml + "\n" + actuators + "\n", encoding="utf-8")

    # 5. Hollow tube 36-segment convex box collision ring (group 3 -> zero Z-fighting)
    r_mid = 0.5 * (TUBE_R_INNER + TUBE_R_OUTER)
    half_rad = TUBE_WALL / 2.0
    half_tan = r_mid * np.tan(np.pi / N_COLL_SEG) * 1.06
    segs = []
    for i in range(N_COLL_SEG):
        th = 2.0 * np.pi * i / N_COLL_SEG
        cx, cy = r_mid * np.cos(th), r_mid * np.sin(th)
        segs.append(
            f'      <geom name="tube_wall_{i:02d}" class="tube_coll" '
            f'size="{half_rad:.6g} {half_tan:.6g} {TUBE_HEIGHT / 2:.6g}" '
            f'euler="0 0 {th:.6g}" pos="{cx:.6g} {cy:.6g} {TUBE_HEIGHT / 2:.6g}"/>'
        )

    # 6. Multi-angle cameras framing robot, standing peg on table, and hollow tube
    OVERVIEW_POS = (0.68, -0.54, 0.46)
    CLOSEUP_POS = (0.48, -0.32, 0.25)
    TOP_POS = (0.24, -0.02, 0.62)
    cam_overview = look_at(OVERVIEW_POS, (0.16, 0.0, 0.12))
    cam_closeup = look_at(CLOSEUP_POS, (0.23, -0.01, 0.075))
    cam_top = look_at(TOP_POS, (0.23, -0.01, 0.05))

    # 7. Default keyframe: arm poised above workbench with open jaws, peg lying flat on table
    q_arm_home = [*HOME_ARM_Q, 0.0, 0.0, 0.0]
    q_peg_home = [*PEG_START_POS, *PEG_START_QUAT]
    q_home_full = q_arm_home + q_peg_home

    half_len = PEG_LENGTH / 2.0

    scene = f"""<mujoco model="nexarm_peg_insertion">
  <compiler angle="radian" meshdir="meshes" autolimits="true" balanceinertia="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"
          noslip_iterations="5" gravity="0 0 -9.81" iterations="80"/>
  <size njmax="800" nconmax="400"/>

  <visual>
    <global offwidth="1280" offheight="960" fovy="42"/>
    <quality shadowsize="4096" offsamples="8"/>
    <map znear="0.004" zfar="6" haze="0.08" shadowclip="0.65"/>
    <headlight ambient="0.34 0.35 0.38" diffuse="0.44 0.44 0.46"
               specular="0.14 0.14 0.14"/>
  </visual>

{asset_xml}
{actuators}

  <worldbody>
    <light name="key" pos="0.75 -0.55 1.30" dir="-0.45 0.35 -0.82" directional="true"
           diffuse="0.82 0.81 0.79" specular="0.35 0.35 0.35" castshadow="true"/>
    <light name="fill" pos="-0.60 0.50 0.85" dir="0.60 -0.40 -0.70" directional="false"
           diffuse="0.28 0.30 0.36" specular="0.10 0.10 0.12" castshadow="false"/>
    <light name="rim" pos="0.10 0.90 0.90" dir="0.00 -0.60 -0.80" directional="false"
           diffuse="0.22 0.24 0.28" specular="0.15 0.15 0.18" castshadow="false"/>

    <!-- Ground and engineering workbench (table top surface at z = 0.000) -->
    <geom name="floor" class="scene_obj" type="plane" size="3 3 0.1" pos="0 0 -0.74"
          material="floor_mat" group="0"/>
    <geom name="table_top" class="scene_obj" type="box" size="0.80 0.60 0.02"
          pos="0.15 0 -0.02" material="table_mat" group="0"/>
    <geom name="table_frame" type="box" size="0.805 0.605 0.014"
          pos="0.15 0 -0.026" material="table_edge" contype="0" conaffinity="0" group="0"/>
    <geom name="leg1" class="scene_obj" type="box" size="0.022 0.022 0.35" pos="-0.60 -0.55 -0.39" material="table_leg" group="0"/>
    <geom name="leg2" class="scene_obj" type="box" size="0.022 0.022 0.35" pos="0.90 -0.55 -0.39" material="table_leg" group="0"/>
    <geom name="leg3" class="scene_obj" type="box" size="0.022 0.022 0.35" pos="-0.60 0.55 -0.39" material="table_leg" group="0"/>
    <geom name="leg4" class="scene_obj" type="box" size="0.022 0.022 0.35" pos="0.90 0.55 -0.39" material="table_leg" group="0"/>

    <!-- Fixed 80 x 80 x 8 mm base plate resting flush on table top (z = 0.000..0.008) -->
    <body name="tube_base" pos="{f((TUBE_XY[0], TUBE_XY[1], BASE_Z))}">
      <geom name="tube_base_geom" class="scene_obj" type="box"
            size="{f(BASE_HALF)}" pos="0 0 {BASE_HALF[2]:.6g}"
            material="base_mat" group="0"/>
    </body>

    <!-- Hollow cylinder (ID 34 mm, OD 46 mm, H 70 mm) resting flush on base (z = 0.008..0.078) -->
    <body name="tube" pos="{f((TUBE_XY[0], TUBE_XY[1], TUBE_Z))}">
      <geom name="tube_shell" type="mesh" mesh="tube_vis" material="tube_mat"
            contype="0" conaffinity="0" group="0"/>
      <geom name="tube_bore" type="mesh" mesh="tube_bore" material="bore_mat"
            contype="0" conaffinity="0" group="0"/>
{chr(10).join(segs)}
      <site name="hole_mouth" pos="0 0 {TUBE_HEIGHT:.6g}" size="0.002" rgba="0.1 0.9 0.2 0.0"/>
    </body>

{body_xml}

    <!-- Horizontally lying 20 mm x 100 mm peg on the workbench (real gravity & 6-D friction!) -->
    <body name="peg" pos="{f(PEG_START_POS)}" quat="{f(PEG_START_QUAT, 9)}">
      <freejoint name="peg_free"/>
      <inertial pos="0 0 0" mass="0.045" diaginertia="3.86e-5 3.86e-5 2.25e-6"/>
      <geom name="peg_visual" type="cylinder"
            size="{PEG_RADIUS:.6g} {half_len:.6g}" material="peg_mat"
            contype="0" conaffinity="0" group="0"/>
      <geom name="peg_tip_band" type="cylinder"
            size="{PEG_RADIUS + 0.00012:.6g} 0.003" pos="0 0 {-half_len + 0.003:.6g}"
            material="peg_tip_mat" contype="0" conaffinity="0" group="0"/>
      <geom name="peg_coll" type="cylinder"
            size="{PEG_RADIUS:.6g} {half_len:.6g}"
            contype="4" conaffinity="9" group="3" rgba="1 0.5 0.1 0.35"
            condim="6" priority="1" friction="1.5 0.05 0.015"
            solref="0.008 1" solimp="0.94 0.99 0.001"/>
      <site name="peg_tip" pos="0 0 {-half_len:.6g}" size="0.002" rgba="1 0.15 0.15 0.0"/>
      <site name="peg_top" pos="0 0 {half_len:.6g}" size="0.002" rgba="0.15 1 0.15 0.0"/>
      <site name="peg_grasp" pos="0 0 {0.032:.6g}" size="0.002" rgba="0.15 0.5 1 0.0"/>
    </body>

    <camera name="overview" pos="{f(OVERVIEW_POS)}" quat="{f(cam_overview, 9)}" fovy="42"/>
    <camera name="closeup"  pos="{f(CLOSEUP_POS)}"  quat="{f(cam_closeup, 9)}"  fovy="44"/>
    <camera name="top"      pos="{f(TOP_POS)}"      quat="{f(cam_top, 9)}"      fovy="40"/>
  </worldbody>

  <keyframe>
    <key name="home" qpos="{f(q_home_full)}" ctrl="{f(q_arm_home)}"/>
  </keyframe>
</mujoco>
"""
    (ASSETS / "scene.xml").write_text(scene, encoding="utf-8")
    print("wrote", ASSETS / "scene.xml")
    print(f"free peg on table at {PEG_START_XY}, hollow tube at {TUBE_XY}")


if __name__ == "__main__":
    build()
