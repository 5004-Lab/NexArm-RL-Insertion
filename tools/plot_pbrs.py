# PBRS 消融对比图：改造前（稠密静态奖励）vs 改造后（势函数差分）
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
RES = Path("results/rl")

def load(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

before = load(RES / "bc240_log_before_pbrs.csv")
after = load(RES / "bc240_log.csv")

fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))
for tag, rows, c in (("改造前 · 静态稠密奖励", before, "#d62728"),
                     ("改造后 · PBRS 势函数差分", after, "#2ca02c")):
    it = [int(r["iter"]) for r in rows]
    ax[0].plot(it, [float(r["ret"]) for r in rows], "o-", color=c, lw=2, label=tag)
    ax[1].plot(it, [100*float(r["success"]) for r in rows], "s-", color=c, lw=2, label=tag)
ax[0].set_title("(a) 平均累计回报：旧奖励靠拖时间刷分", fontsize=12)
ax[0].set_xlabel("PPO 迭代 (×8192 步)"); ax[0].set_ylabel("episode return")
ax[0].grid(alpha=0.3); ax[0].legend(fontsize=10)
ax[1].set_title("(b) 完整任务成功率：旧奖励 90%→0%，PBRS 稳定在 80–100%", fontsize=12)
ax[1].set_xlabel("PPO 迭代"); ax[1].set_ylabel("success rate [%]")
ax[1].set_ylim(-5, 108); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=10)
fig.suptitle("Reward Hacking 消融对照：PBRS 改造前 vs 改造后（同 500 条专家轨迹、同超参）", fontsize=13)
fig.tight_layout()
out = RES / "pbrs_ablation.png"
fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
print("saved", out.name)
