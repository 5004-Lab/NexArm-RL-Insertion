import csv, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

def load(p):
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows

names = [("random", "随机策略"), ("ppo", "PPO (端到端)"), ("rule", "规则专家")]
data = {}
for key, label in names:
    rows = load(f"results/rl/eval_{key}.csv")
    n = len(rows); succ = sum(int(r["success"]) for r in rows)
    data[label] = dict(
        n=n, succ=succ,
        rate=100.0 * succ / n,
        steps=np.mean([int(r["steps"]) for r in rows]),
        stages={s: 100.0 * sum(int(r[s]) for r in rows) / n
                for s in ("grasped", "lifted", "carried", "inserted", "released")},
        errs=np.mean([float(r["err_xy"]) * 1000 for r in rows]),
        depth=np.mean([float(r["depth"]) * 1000 for r in rows]),
    )

fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
labels = list(data)
colors = ["#d9534f", "#3b7dd8", "#3f9c5a"]
ax[0].bar(labels, [data[l]["rate"] for l in labels], color=colors)
ax[0].set_title("(a) 完整任务成功率 [%]  n=50")
for i, l in enumerate(labels):
    ax[0].text(i, data[l]["rate"] + 1, f'{data[l]["rate"]:.0f}', ha="center", fontsize=11)
ax[0].set_ylim(0, 115)

stages = ["grasped", "lifted", "carried", "inserted", "released"]
w = 0.26
x = np.arange(len(stages))
for i, l in enumerate(labels):
    ax[1].bar(x + (i - 1) * w, [data[l]["stages"][s] for s in stages], w, label=l, color=colors[i])
ax[1].set_xticks(x); ax[1].set_xticklabels(["抓取", "提起", "搬运", "插入", "释放"])
ax[1].set_title("(b) 六阶段达成率 [%]"); ax[1].legend(fontsize=9)

ax[2].bar(labels, [data[l]["steps"] for l in labels], color=colors)
ax[2].set_title("(c) 平均执行步数"); ax[2].set_ylim(0, 380)
for i, l in enumerate(labels):
    ax[2].text(i, data[l]["steps"] + 6, f'{data[l]["steps"]:.0f}', ha="center", fontsize=11)

ax[3].bar(labels, [data[l]["depth"] for l in labels], color=colors)
ax[3].set_title("(d) 平均插入深度 [mm]"); ax[3].set_ylim(0, 85)
for i, l in enumerate(labels):
    ax[3].text(i, data[l]["depth"] + 1.5, f'{data[l]["depth"]:.1f}', ha="center", fontsize=11)
plt.tight_layout()
plt.savefig("results/rl/policy_comparison_full.png", dpi=130)
print("wrote results/rl/policy_comparison_full.png")
for l in labels:
    d = data[l]
    print(f"{l}: success {d['succ']}/{d['n']} ({d['rate']:.0f}%)  steps {d['steps']:.1f}  "
          f"depth {d['depth']:.1f}mm  err {d['errs']:.1f}mm")
