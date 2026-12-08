"""端到端完整任务的自动化验收测试。

运行：
    cd NexArm_RL_Insertion
    python tests/test_full_task.py

任何一条 FAIL 都说明 reset/奖励/成功判定没有满足"从桌面自主抓取"的要求。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from rl.env.nexarm_pick_insert_env import JAW_OPEN, NexArmPickInsertEnv

PASS, FAIL = [], []


def check(name: str, cond: bool, detail: str = ""):
    (PASS if cond else FAIL).append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def main():
    env = NexArmPickInsertEnv(curriculum_stage=4)
    obs, info = env.reset(seed=2024)

    # ---------------------------------------------------------------- 1
    peg = env.current_peg_center()
    check("test_reset_starts_with_rod_on_table",
          peg[2] < 0.020,
          f"peg z = {peg[2]*1000:.1f} mm (must be < 20 mm, i.e. lying on the bench)")

    # ---------------------------------------------------------------- 2
    jaw = env.data.qpos[6:8].copy()
    check("test_gripper_starts_open",
          np.allclose(jaw, JAW_OPEN, atol=1e-6),
          f"jaw qpos = {np.round(jaw,5)} vs JAW_OPEN = {np.round(JAW_OPEN,5)}")

    # ---------------------------------------------------------------- 3
    welded = bool(env.data.eq_active[0]) if env.model.neq > 0 else False
    check("test_object_is_not_initially_attached",
          (not welded) and (not getattr(env, "_held", False)),
          f"weld active = {welded}, held flag = {getattr(env, '_held', None)}")

    # ---------------------------------------------------------------- 4
    # 夹爪闭合但远离圆柱时，不能判定为"已抓取"
    env.reset(seed=7)
    fresh = NexArmPickInsertEnv(curriculum_stage=1)
    fresh.reset(seed=7)
    for _ in range(40):                      # 闭嘴，但一直在 home 位（离圆柱很远）
        fresh.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    far = np.linalg.norm(fresh.current_peg_center() - fresh.data.qpos[:3])
    check("test_grasp_requires_physical_contact",
          not fresh._grasped,
          f"closed jaw far from rod -> grasped = {fresh._grasped}")

    # ---------------------------------------------------------------- 5
    # 规则抓取脚本能把圆柱抬离桌面（证明物理上可抓）
    ok_lift = False
    detail = ""
    if hasattr(env, "_scripted_grasp_and_hover"):
        try:
            env.reset(seed=11)
            z0 = env.current_peg_center()[2]
            env._scripted_grasp_and_hover(np.random.default_rng(0))
            z1 = env.current_peg_center()[2]
            ok_lift = (z1 - z0) > 0.03
            detail = f"peg z {z0*1000:.1f} -> {z1*1000:.1f} mm"
        except Exception as exc:            # noqa: BLE001
            detail = f"scripted pick-up raised: {exc}"
    check("test_object_can_be_lifted", ok_lift, detail)

    # ---------------------------------------------------------------- 6
    # 只插入、未经历抓取/提起，不能算完整任务成功
    env.reset(seed=13)
    env._stage = 5                          # 伪造"已到插入阶段"
    env._grasped = False
    env._lifted = False
    fake_ok = env._is_task_success(err_xy=0.001, depth=0.05, tilt=0.01, force=0.0)
    check("test_full_task_requires_all_stages", not fake_ok,
          "insertion alone must not be reported as a full-task success")

    # ---------------------------------------------------------------- 7
    # 成功必须要求释放（require_release=true 时不张开夹爪不能算成功）
    env.reset(seed=17)
    env._stage = 5
    env._grasped = env._lifted = env._carried = env._inserted = True
    env._released = False
    no_release = env._is_task_success(err_xy=0.001, depth=0.05, tilt=0.01, force=0.0)
    env._released = True
    with_release = env._is_task_success(err_xy=0.001, depth=0.05, tilt=0.01, force=0.0)
    check("test_success_requires_release", (not no_release) and with_release,
          f"no-release = {no_release}, released = {with_release}")

    print("\n" + "=" * 60)
    print(f"PASSED {len(PASS)} / {len(PASS)+len(FAIL)}")
    if FAIL:
        print("FAILED: " + ", ".join(FAIL))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
