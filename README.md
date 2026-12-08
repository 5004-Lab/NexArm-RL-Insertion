# NexArm-RL-Insertion

基于 MuJoCo 的 NexArm 五轴机械臂端到端强化学习抓取—插入仿真工程。圆柱工件初始平放在工作台上、夹爪保持张开且不设虚拟绑定约束（`weld`），单个 PPO 策略网络在 220° 扇形环带内连续完成「接近 → 纯摩擦抓取 → 抬升翻转 → 跨方位搬运 → 竖直插入中空圆筒 → 松爪释放」。

当前全部工作在 MuJoCo 仿真中基于低维状态完成，尚未接入真实相机图像输入，也未部署到真机。

## 场景与效果预览

### 仿真场景与六阶段纯物理抓插

基于 Hiwonder 官方 URDF 与 STL 网格重建自包含 MJCF 场景（`assets/scene.xml`）。工件为 Ø20 × 100 mm 自由刚体圆柱，目标为内径 34 mm、深 70 mm 的中空圆筒（单边装配间隙 7 mm），依靠左右夹爪垫片的 6 维椭圆摩擦完成提举与翻转。

[![NexArm MuJoCo 四视角仿真场景](docs/figures/scene_4views.png)](docs/figures/scene_4views.png)

[![无绑定约束下的六阶段抓插过程](docs/figures/pick_insert_6stages.png)](docs/figures/pick_insert_6stages.png)

### 四策略对比与 220° 扇形分布

在 50 组独立未见测试种子（`8000–8049`）上，于同一环境和统一中立起始位姿下对比随机策略、规则专家、行为克隆（BC）与端到端 PPO。

[![220 度全域四策略对比](docs/figures/four_policy_240.png)](docs/figures/four_policy_240.png)

[![PPO 在 220 度扇形环带内的 50 组测试分布](docs/figures/coverage_240.png)](docs/figures/coverage_240.png)

### 奖励函数消融：静态稠密奖励 vs 势函数差分奖励（PBRS）

使用逐帧静态稠密奖励时，策略通过悬停在筒口上方拖满步数获取更高累计回报（回报 `409 → 747`，成功率 `90% → 0%`）。改用有界势函数差分塑形（PBRS）并叠加固定步长惩罚后，原地悬停净收益为负，回报与成功率恢复同向变化。

[![静态稠密奖励与 PBRS 消融对比](docs/figures/pbrs_ablation.png)](docs/figures/pbrs_ablation.png)

## 环境要求

- Python 3.10–3.12（实测环境：Python 3.12、MuJoCo 4.1.0、Gymnasium 1.4.0、PyTorch、Stable-Baselines3）
- 全部训练与评估可在 CPU 上运行，不强依赖 GPU。

安装依赖：

```bash
python -m pip install -r requirements.txt
```

## 快速开始

### 1. 运行物理一致性测试

验证初始平放、夹爪全开、无 `weld` 绑定、双侧接触判抓与松爪稳定释放等 7 项门控检查：

```bash
python tests/test_full_task.py
python tests/test_env.py
```

### 2. 打开 MuJoCo 交互场景与已训练 PPO 演示

仓库已附带验证过的轻量权重（`checkpoints/rl/ppo_full_240_best.zip`），克隆后可直接运行实时 3D 演示：

```bash
# 实时播放端到端 PPO 策略（220° 扇形环带）
python open_ppo_demo.py --seed 8000 --speed 1.0

# 查看静态仿真场景或纯物理规则抓插演示
python open_scene.py
python open_scene.py --demo
```

### 3. 复现四策略评估（50 组未见种子）

```bash
python rl/evaluate_240.py --episodes 50 --seed0 8000
```

结果输出到 `results/rl/eval240_{random,rule,bc,ppo}.csv`。仓库已保留对应评估 CSV 供核对。

### 4. 重新训练（行为克隆预热 + PPO 在线微调）

```bash
python rl/train_bc_ppo.py --expert-episodes 500 --ppo-steps 81920 --tag pbrs
```

### 5. 录制双视角演示视频与生成图表

```bash
python tools/render_dual_240.py
python tools/plot_240.py
python tools/plot_coverage_240.py
python tools/plot_pbrs.py
```

## 实验结果

同环境、同未见测试种子（`8000–8049`，每策略 50 回合），所有策略均仅通过 `env.step(action)` 驱动物理仿真：

| 测试范围 | 策略 | 完整成功率 | 平均步数 | 平均插入深度 | 平均水平误差 | 抓 / 提 / 搬 / 插 / 放 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 局部单侧 | Random | 0 / 50 (0%) | 320.0 | 0.0 mm | 175.0 mm | 6 / 0 / 0 / 0 / 0 |
| 局部单侧 | BC 预热 | 46 / 50 (92%) | 129.4 | 68.0 mm | 5.4 mm | 49 / 49 / 49 / 49 / 48 |
| 局部单侧 | PPO 端到端 | **48 / 50 (96%)** | **118.3** | 66.8 mm | **2.8 mm** | 50 / 50 / 50 / 48 / 48 |
| 220° 全域 | Random | 0 / 50 (0%) | 360.0 | 0.0 mm | 287.5 mm | 0 / 0 / 0 / 0 / 0 |
| 220° 全域 | Rule 专家 | 50 / 50 (100%) | 172.7 | 69.8 mm | 0.5 mm | 50 / 50 / 50 / 50 / 50 |
| 220° 全域 | BC 预热 | 47 / 50 (94%) | 181.7 | 67.0 mm | 10.7 mm | 50 / 50 / 48 / 48 / 48 |
| 220° 全域 | PPO 端到端 | 43 / 50 (86%) | 206.3 | 64.0 mm | 3.9 mm | 50 / 50 / 50 / 47 / 46 |

- 原始逐回合数据见 `results/rl/eval4_*.csv`、`results/rl/eval240_*.csv` 及奖励消融日志 `results/rl/pbrs_log.csv`、`results/rl/bc240_log_before_pbrs.csv`。
- 220° 全域中 PPO 的 7 例未通过样本中，3 例已插入至 68.8–69.8 mm 筒底（因松爪后水平误差或倾角略超 `4.5 mm / 6°` 阈值未计入），其余 4 例卡在筒口且全部集中于 `+99°` 至 `+107°` 的最左侧边缘。

## 目录结构

```text
NexArm-RL-Insertion/
├── assets/
│   ├── scene.xml                     # 自包含 MuJoCo 场景（由 tools/build_assets.py 生成）
│   ├── nexarm_body.xml               # 机械臂连杆与关节定义
│   ├── nexarm_assets.xml             # 网格与材质引用
│   ├── meshes/*.STL                  # NexArm 官方网格与中空圆筒网格
│   └── urdf/nexarm.urdf              # 官方 URDF 副本
├── baselines/
│   ├── rule_full_task.py             # 220° 全域纯 env.step 规则专家
│   └── policies.py                   # 基础对照策略
├── checkpoints/rl/                   # 已验证的轻量 PPO / BC 权重（<1 MB）
├── configs/
│   ├── rl_env.yaml                   # 端到端环境、工作空间与奖励配置
│   ├── ppo.yaml                      # PPO 超参数
│   └── env.yaml                      # 基础场景配置
├── docs/figures/                     # README 展示图
├── envs/nexarm_insertion_env.py      # 基础场景测试环境
├── rl/
│   ├── env/nexarm_pick_insert_env.py # 极坐标 36 维观测 / 6 维连续动作 Gymnasium 环境
│   ├── rewards.py                    # PBRS 势函数差分奖励与六阶段顺序判定
│   ├── train_bc_ppo.py               # 规则示范采集 + BC（Actor/Critic）预热 + PPO 微调
│   ├── train.py                      # 课程训练脚本
│   ├── evaluate_240.py               # 220° 全域四策略评估脚本
│   └── evaluate.py                   # 多条件评估脚本
├── results/rl/                       # 评估与消融原始 CSV
├── tests/
│   ├── test_full_task.py             # 7 项物理真实性与端到端门控测试
│   └── test_env.py                   # 场景与运动学基础测试
├── tools/                            # 资产生成、工作空间核验、绘图与视频渲染脚本
├── utils/kinematics.py               # 5 自由度俯仰约束解析 / DLS 逆运动学
├── open_ppo_demo.py                  # PPO 实时 3D 查看器入口
├── open_scene.py                     # 场景与纯物理规则演示入口
└── requirements.txt
```

## 已知局限与后续计划

- **220° 全域 PPO 后期回落**：无 KL 散度锚定时，在线 PPO 在迭代后期（第 8–10 轮）出现策略漂移，50 组完整成功率（86%）仍略低于纯 BC（94%）；后续拟在 PPO 目标中加入相对 BC 策略的 KL 约束。
- **边缘区域与末段对准**：真实卡口失败集中在最左侧接近关节限位的区域，精细接触适应仍待通过域随机化加强。
- **构型与朝向限制**：NexArm 为 5 转动关节 + 1 平行夹爪（无腕部偏航轴），当前圆柱默认沿机械臂径向平放（带小幅随机偏角）；任意大偏航横放工件需要多步拨正或换手策略。
- **视觉闭环与真机迁移**：当前使用仿真低维真值状态，尚未接入腕部相机或外部视觉位姿估计，也未完成舵机柔性与摩擦参数的真机辨识。

## 参考

- [5004-Lab/nexarm-console](https://github.com/5004-Lab/nexarm-console)
- [5004-Lab/NexArm-ImitationLab](https://github.com/5004-Lab/NexArm-ImitationLab)
- [Hiwonder/NexArm](https://github.com/Hiwonder/NexArm)（URDF 与 STL 网格来源，本项目仅用于学术学习，未做商业再分发）
- [MuJoCo](https://mujoco.readthedocs.io/)、[Gymnasium](https://gymnasium.farama.org/)、[Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
