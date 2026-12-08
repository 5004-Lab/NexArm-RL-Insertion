"""Self-checking tests for the pure-physics NexArm pick-and-insert scene & env.

Run with:  python tests/test_env.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.nexarm_insertion_env import NexArmPegInsertionEnv  # noqa: E402
from utils.kinematics import NexArmKinematics  # noqa: E402


def test_scene_loads_and_peg_lies_on_table():
    env = NexArmPegInsertionEnv()
    # 8 actuated robot joints + 7 freejoint DOFs for the horizontal lying peg = 15 qpos
    assert env.model.nq == 15 and env.model.nu == 8
    mujoco.mj_resetDataKeyframe(env.model, env.data, 0)
    for _ in range(250):
        mujoco.mj_step(env.model, env.data)
    tip = env.get_peg_tip()
    # Lying horizontally on table -> cylinder centerline at z = radius = 0.010 m, tilt = 90 deg
    assert abs(tip[2] - 0.010) < 0.002, f"peg did not rest horizontally on table: tip_z={tip[2]}"
    assert abs(np.degrees(env._tilt()) - 90.0) < 1.5, f"peg not horizontal: tilt={np.degrees(env._tilt()):.2f} deg"
    assert env.data.ncon > 0, "peg has no contact with table"
    env.close()


def test_observation_space():
    env = NexArmPegInsertionEnv()
    obs, _ = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    # Peg should be lifted cleanly above the table by pure friction (no drop!)
    tip = env.get_peg_tip()
    assert tip[2] > 0.085, f"peg slipped/dropped during reset pick-up: tip_z={tip[2]:.4f}"
    env.close()


def test_actions_move_the_tip():
    """Each of the 6 discrete actions must move the friction-held peg tip in the commanded axis."""
    env = NexArmPegInsertionEnv()
    env.reset(seed=2)
    signs = np.array([
        [1, 0, 0], [-1, 0, 0], [0, 1, 0],
        [0, -1, 0], [0, 0, 1], [0, 0, -1],
    ], float)
    for a in range(6):
        tip0 = env.get_peg_tip().copy()
        for _ in range(3):
            env.step(a)
        d = env.get_peg_tip() - tip0
        assert abs(d @ signs[a]) > 0.0015, f"action {a} barely moved: {d}"
        assert abs(d @ signs[a]) > 0.5 * np.linalg.norm(d), f"action {a} moved mostly off-axis: {d}"
    env.close()


def test_success_after_aligned_insertion():
    """Align over the hollow tube and descend along Cartesian Z -> deep real insertion."""
    env = NexArmPegInsertionEnv()
    env.reset(seed=3)
    hole = env.hole_center.copy()
    p_cur = env.kin.current_grasp_center()
    tip_cur = env.get_peg_tip()
    xy_off = tip_cur[:2] - p_cur[:2]
    # Align peg_tip over hole center, then descend vertically into the hollow bore
    p_align = np.array([hole[0] - xy_off[0], hole[1] - xy_off[1], hole[2] + env._grasp_z_offset + 0.020])
    p_insert = np.array([hole[0] - xy_off[0], hole[1] - xy_off[1], hole[2] + env._grasp_z_offset - 0.045])
    env._move_cartesian(p_cur, p_align, np.array([0.0205, -0.0205]), steps=180, n_seg=15)
    env._move_cartesian(p_align, p_insert, np.array([0.0205, -0.0205]), steps=280, n_seg=25)
    for _ in range(60):
        mujoco.mj_step(env.model, env.data)
    assert env._depth() > 0.030, f"depth only {env._depth()*1000:.1f} mm"
    assert np.degrees(env._tilt()) < 3.0, f"excessive tilt: {np.degrees(env._tilt()):.2f} deg"
    env.close()


def test_ik_accuracy():
    env = NexArmPegInsertionEnv()
    env.reset(seed=4)
    kin = NexArmKinematics(env.model, env.data)
    rng = np.random.default_rng(0)
    p0 = kin.current_grasp_center()
    errs = []
    for _ in range(8):
        t = p0 + np.array([
            rng.uniform(-0.015, 0.015),
            rng.uniform(-0.015, 0.015),
            rng.uniform(-0.030, 0.010),
        ])
        r = kin.solve_grasp_center(t, env.data.qpos[:5].copy(), iters=120)
        if r.converged:
            errs.append(r.pos_err)
    assert len(errs) >= 7, "too few converged IK targets"
    assert np.mean(errs) < 2e-3, f"mean IK error {np.mean(errs)*1000:.2f} mm"
    env.close()


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as exc:
                fails += 1
                print(f"FAIL  {name}: {exc}")
    print("all tests passed" if not fails else f"{fails} test(s) failed")
    sys.exit(1 if fails else 0)
