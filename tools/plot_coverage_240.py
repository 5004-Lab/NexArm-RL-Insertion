"""240-degree annular-sector coverage plot.

Draws the physical workspace of NexArm (joint1 +-119.7 deg) as an annular
sector and scatters the actual peg / tube placements of every test episode,
coloured by PPO outcome.  This is the figure that shows "any bearing in the
220-degree sector works", which the old rectangular sampling never could.

    python tools/plot_coverage_240.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

AZ_LIMIT = 119.7          # joint1 +-2.09 rad
PEG_R = (125, 205)        # mm
TUBE_R = (215, 380)       # mm


def load(prefix, policy):
    p = ROOT / "results" / "rl" / f"eval240_{policy}.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def draw_sector(ax, r0, r1, color, label, alpha=0.10):
    th = np.deg2rad(np.linspace(-AZ_LIMIT, AZ_LIMIT, 200))
    ax.fill_between(th, r0, r1, color=color, alpha=alpha, lw=0)
    for r in (r0, r1):
        ax.plot([np.deg2rad(-AZ_LIMIT), np.deg2rad(AZ_LIMIT)], [r, r],
                color=color, lw=1.2, alpha=0.8)
    ax.plot([np.deg2rad(-AZ_LIMIT)] * 2, [r0, r1], color=color, lw=1.2, alpha=0.8)
    ax.plot([np.deg2rad(AZ_LIMIT)] * 2, [r0, r1], color=color, lw=1.2, alpha=0.8)
    ax.annotate(label, xy=(0.0, (r0 + r1) / 2), ha="center", va="center",
                fontsize=11, color=color, weight="bold")


def main():
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.set_thetamin(-AZ_LIMIT)
    ax.set_thetamax(AZ_LIMIT)
    ax.set_rlim(0, 420)

    draw_sector(ax, *PEG_R, "#4C9BE8", "圆柱可放置环带\n125–205 mm")
    draw_sector(ax, *TUBE_R, "#E8934C", "圆筒可放置环带\n215–380 mm")

    styles = {"rule": ("#2E8B57", "o", "规则专家"),
              "ppo": ("#C0392B", "*", "PPO 端到端")}

    for key, (color, marker, label) in styles.items():
        rows = load("eval240", key)
        if not rows:
            continue
        ok_p = [(np.deg2rad(float(r["az_peg"])), float(r["r_peg"]))
                for r in rows if r["success"] == "1"]
        bad_p = [(np.deg2rad(float(r["az_peg"])), float(r["r_peg"]))
                 for r in rows if r["success"] != "1"]
        ok_t = [(np.deg2rad(float(r["az_tube"])), float(r["r_tube"]))
                for r in rows if r["success"] == "1"]
        bad_t = [(np.deg2rad(float(r["az_tube"])), float(r["r_tube"]))
                 for r in rows if r["success"] != "1"]
        for pts, alpha in ((ok_p, 0.95), (ok_t, 0.55)):
            if pts:
                th, rr = zip(*pts)
                ax.scatter(th, rr, s=46, marker=marker, color=color,
                           alpha=alpha, edgecolors="white", linewidths=0.6,
                           zorder=5, label=None)
        if bad_p or bad_t:
            for pts in (bad_p, bad_t):
                if pts:
                    th, rr = zip(*pts)
                    ax.scatter(th, rr, s=90, marker="x", color="black",
                               linewidths=1.8, zorder=6)

    ax.set_title("NexArm 220° 可达扇形环带内的测试摆放分布\n"
                 "实心=圆柱位置（绿=规则成功 / 红星=PPO 成功），浅色=圆筒位置，黑叉=失败",
                 fontsize=13, pad=22)
    ax.grid(alpha=0.35)
    fig.tight_layout()
    out = ROOT / "results" / "rl" / "workspace_240_coverage.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
