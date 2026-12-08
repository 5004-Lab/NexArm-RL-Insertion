import csv, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

def load(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))

log = load("results/rl/bc_ppo_log.csv")
xs = [int(r["timesteps"]) for r in log]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(xs, [float(r["ret"]) for r in log], "o-", color="#3b7dd8")
ax[0].set_title("(a) PPO 微调：评估平均回报"); ax[0].set_xlabel("timesteps")
ax[1].plot(xs, [100*float(r["success"]) for r in log], "o-", color="#3f9c5a", label="完整")
ax[1].plot(xs, [100*float(r["lifted"]) for r in log], "s--", color="#3b7dd8", label="提起")
ax[1].plot(xs, [100*float(r["inserted"]) for r in log], "^--", color="#f07c00", label="插入")
ax[1].set_title("(b) PPO 微调：分阶段成功率 [%]"); ax[1].set_xlabel("timesteps"); ax[1].legend()
ax[2].plot(xs, [float(r["steps"]) for r in log], "o-", color="#d9534f")
ax[2].set_title("(c) PPO 微调：平均步数"); ax[2].set_xlabel("timesteps")
plt.tight_layout(); plt.savefig("results/rl/ppo_training_curve.png", dpi=130)
print("wrote training curve")

names = [("random","随机","#d9534f"),("rule","规则专家","#3f9c5a"),
         ("bc","BC 预热","#8e6bbf"),("ppo","PPO 端到端","#3b7dd8")]
stages = ["grasped","lifted","carried","inserted","released"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
labs = [n[1] for n in names]; cols = [n[2] for n in names]
rows = {k: load(f"results/rl/eval4_{k}.csv") for k,_,_ in names}
succ = [100*sum(int(r["success"]) for r in rows[k])/len(rows[k]) for k,_,_ in names]
ax[0].bar(labs, succ, color=cols)
for i,v in enumerate(succ): ax[0].text(i, v+1.5, f"{v:.0f}", ha="center", fontsize=11)
ax[0].set_title("(a) 完整任务成功率 [%]  n=50"); ax[0].set_ylim(0,115)
w=0.2; x=np.arange(len(stages))
for i,(k,lab,c) in enumerate(names):
    ax[1].bar(x+(i-1.5)*w, [100*sum(int(r[s]) for r in rows[k])/len(rows[k]) for s in stages], w, label=lab, color=c)
ax[1].set_xticks(x); ax[1].set_xticklabels(["抓取","提起","搬运","插入","释放"]); ax[1].set_title("(b) 六阶段达成率 [%]"); ax[1].legend(fontsize=8)
steps = [np.mean([int(r["steps"]) for r in rows[k]]) for k,_,_ in names]
ax[2].bar(labs, steps, color=cols)
for i,v in enumerate(steps): ax[2].text(i, v+6, f"{v:.0f}", ha="center", fontsize=11)
ax[2].set_title("(c) 平均执行步数"); ax[2].set_ylim(0, 380)
plt.tight_layout(); plt.savefig("results/rl/four_policy_comparison.png", dpi=130)
print("wrote comparison")
