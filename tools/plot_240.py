# -*- coding: utf-8 -*-
"""训练曲线 + 四策略对比图（数据全部来自真实 CSV）。"""
import csv, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "rl"

def read_csv(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

# ---------- 训练曲线 ----------
log = read_csv(RES / "bc240_log.csv")
it = [int(r["iter"]) for r in log]
succ = [float(r["success"]) * 100 for r in log]
ret = [float(r["ret"]) for r in log]
steps = [float(r["steps"]) for r in log]

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
ax[0].plot(it, ret, "o-", color="#1f77b4", lw=2)
ax[0].set_title("(a) PPO 微调 · 平均累计回报", fontsize=12)
ax[0].set_xlabel("PPO 迭代 (×8192 步)"); ax[0].set_ylabel("episode return")
ax[0].grid(alpha=0.3)

ax[1].plot(it, succ, "s-", color="#d62728", lw=2)
ax[1].set_title("(b) PPO 微调 · 完整任务成功率", fontsize=12)
ax[1].set_xlabel("PPO 迭代"); ax[1].set_ylabel("success rate [%]")
ax[1].set_ylim(-5, 105); ax[1].grid(alpha=0.3)

ax[2].plot(it, steps, "^-", color="#2ca02c", lw=2)
ax[2].set_title("(c) PPO 微调 · 平均执行步数", fontsize=12)
ax[2].set_xlabel("PPO 迭代"); ax[2].set_ylabel("steps")
ax[2].grid(alpha=0.3)

fig.suptitle("BC 预热后 PPO 端到端微调（220° 全域，reward hacking 导致成功率崩塌）", fontsize=13)
fig.tight_layout()
out1 = RES / "ppo_training_curve_240.png"
fig.savefig(out1, dpi=150, bbox_inches="tight"); plt.close(fig)
print("saved", out1.name)

# ---------- 四策略对比 ----------
pols = ["random", "rule", "bc", "ppo"]
names = {"random": "Random", "rule": "Rule-based", "bc": "BC warmstart", "ppo": "PPO end-to-end"}
colors = {"random": "#8c8c8c", "rule": "#2ca02c", "bc": "#9467bd", "ppo": "#d62728"}
rows = {}
for p in pols:
    rows[p] = read_csv(RES / f"eval240_{p}.csv")

def rate(p, key):
    v = [r[key].strip().lower() in ("true", "1", "1.0") for r in rows[p]]
    return 100.0 * sum(v) / len(v)

fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
x = np.arange(len(pols)); w = 0.6
vals = [rate(p, "success") for p in pols]
bars = ax[0].bar(x, vals, w, color=[colors[p] for p in pols], edgecolor="black", lw=0.6)
for b, v in zip(bars, vals):
    ax[0].text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.0f}%", ha="center", fontsize=11, fontweight="bold")
ax[0].set_xticks(x); ax[0].set_xticklabels([names[p] for p in pols], fontsize=11)
ax[0].set_ylabel("完整任务成功率 [%]", fontsize=11)
ax[0].set_title("(a) 50 个全域测试种子的完整任务成功率", fontsize=12)
ax[0].set_ylim(0, 112); ax[0].grid(axis="y", alpha=0.3)

stage_keys = ["grasped", "lifted", "carried", "inserted", "released"]
stage_names = ["抓取", "提起", "搬运", "插入", "释放"]
for i, p in enumerate(pols):
    yy = [rate(p, k) for k in stage_keys]
    ax[1].plot(range(len(stage_keys)), yy, "o-", color=colors[p], lw=2, label=names[p])
ax[1].set_xticks(range(len(stage_keys))); ax[1].set_xticklabels(stage_names, fontsize=11)
ax[1].set_ylabel("阶段达成率 [%]", fontsize=11)
ax[1].set_title("(b) 六阶段（缺完整任务）逐阶段达成率", fontsize=12)
ax[1].set_ylim(-5, 108); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=10)

fig.suptitle("220° 全域 · 四种策略公平对比（同一 env、种子 8000–8049、各 50 回合）", fontsize=13)
fig.tight_layout()
out2 = RES / "four_policy_comparison_240.png"
fig.savefig(out2, dpi=150, bbox_inches="tight"); plt.close(fig)
print("saved", out2.name)

for p in pols:
    st = [float(r["steps"]) for r in rows[p]]
    print(f"{names[p]:16s} success={rate(p,'success'):5.1f}%  steps={np.mean(st):6.1f}")
