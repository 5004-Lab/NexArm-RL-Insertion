"""Analyze the official NexArm URDF: joint chain, FK, mesh bounding boxes."""
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "_src_urdf" / "nexarm.urdf"
MESH = ROOT / "assets" / "meshes"


def stl_bbox(path: Path):
    """Return (min, max) of a binary or ascii STL."""
    raw = path.read_bytes()
    if raw[:5] == b"solid" and b"facet" in raw[:2000]:
        verts = []
        for line in raw.decode("utf-8", "ignore").splitlines():
            s = line.strip().split()
            if s and s[0] == "vertex":
                verts.append([float(x) for x in s[1:4]])
        v = np.array(verts)
    else:
        n = struct.unpack("<I", raw[80:84])[0]
        arr = np.frombuffer(raw[84:84 + n * 50], dtype=np.uint8).reshape(n, 50)
        v = arr[:, 12:48].copy().view("<f4").reshape(-1, 3).astype(np.float64)
    return v.min(0), v.max(0), len(v)


def rpy_to_R(rpy):
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def main():
    tree = ET.parse(URDF)
    root = tree.getroot()
    joints = {}
    for j in root.findall("joint"):
        parent = j.find("parent").get("link")
        child = j.find("child").get("link")
        o = j.find("origin")
        xyz = np.array([float(x) for x in (o.get("xyz") or "0 0 0").split()])
        rpy = [float(x) for x in (o.get("rpy") or "0 0 0").split()]
        ax = j.find("axis")
        axis = np.array([float(x) for x in ax.get("xyz").split()]) if ax is not None else None
        lim = j.find("limit")
        joints[child] = dict(name=j.get("name"), type=j.get("type"), parent=parent,
                             xyz=xyz, rpy=rpy, axis=axis,
                             lower=float(lim.get("lower")) if lim is not None and lim.get("lower") else 0.0,
                             upper=float(lim.get("upper")) if lim is not None and lim.get("upper") else 0.0)

    print("=== kinematic chain (q=0) ===")
    T = {root.find("link").get("name"): np.eye(4)}
    order = []

    def walk(link, depth=0):
        order.append((link, depth))
        for child, j in joints.items():
            if j["parent"] == link:
                walk(child, depth + 1)

    walk("base_link")
    for link, depth in order:
        if link == "base_link":
            continue
        j = joints[link]
        Tp = T[j["parent"]]
        M = np.eye(4)
        M[:3, :3] = rpy_to_R(j["rpy"])
        M[:3, 3] = j["xyz"]
        T[link] = Tp @ M
        p = T[link][:3, 3]
        print(f"{'  ' * depth}{link:16s} joint={j['name']:18s} {j['type']:9s} "
              f"pos=({p[0]:+.4f},{p[1]:+.4f},{p[2]:+.4f}) "
              f"axis={None if j['axis'] is None else np.round(j['axis'],4)} "
              f"lim=[{j['lower']:+.3f},{j['upper']:+.3f}]")

    print("\n=== mesh bounding boxes (local frame) ===")
    for f in sorted(MESH.glob("*.STL")):
        mn, mx, n = stl_bbox(f)
        print(f"{f.stem:20s} n={n:7d} min=({mn[0]:+.4f},{mn[1]:+.4f},{mn[2]:+.4f}) "
              f"max=({mx[0]:+.4f},{mx[1]:+.4f},{mx[2]:+.4f}) size={np.round(mx - mn, 4)}")

    print("\n=== masses ===")
    for link in root.findall("link"):
        m = link.find("inertial/mass")
        i = link.find("inertial/inertia")
        print(f"{link.get('name'):18s} mass={m.get('value') if m is not None else 0} "
              f"I=({i.get('ixx')},{i.get('iyy')},{i.get('izz')})")


if __name__ == "__main__":
    main()
