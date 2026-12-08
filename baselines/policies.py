"""Baseline policies that share the environment's discrete action interface.

Both policies only look at the observations the RL agent sees (or at the raw
geometry through the environment helper), so the comparison in evaluate.py is
apples-to-apples: same scenes, same action set, same success test.
"""
from __future__ import annotations

import numpy as np

# Action indices, matching envs.nexarm_insertion_env.ACTIONS
AXIS_PX, AXIS_NX, AXIS_PY, AXIS_NY, AXIS_PZ, AXIS_NZ = range(6)


class RandomPolicy:
    """Uniform random action every step (seeded, so runs are reproducible)."""

    name = "Random"

    def __init__(self, seed: int = 0, n_actions: int = 6):
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions

    def reset(self, env=None) -> None:
        pass

    def act(self, obs=None, env=None) -> int:
        return int(self.rng.integers(self.n_actions))


class HeuristicPolicy:
    """Hand-crafted rule: descend to the approach height, null the XY error,
    then push straight down.  It is deliberately simple -- a fair yardstick for
    "can RL beat a sensible script?", not a tuned controller.
    """

    name = "Heuristic"

    def __init__(self, xy_tol: float = 0.003, z_approach: float = 0.010,
                 max_hover_steps: int = 40):
        self.xy_tol = xy_tol
        self.z_approach = z_approach
        self.max_hover_steps = max_hover_steps
        self.steps = 0

    def reset(self, env=None) -> None:
        self.steps = 0

    def act(self, obs=None, env=None) -> int:
        self.steps += 1
        err = np.asarray(env.get_alignment_error(), dtype=float)  # (dx, dy)
        tip_z = float(env.get_peg_tip()[2])
        hole_z = float(env.get_hole_center()[2])
        dz = tip_z - hole_z

        # 1) coarse XY centring: always correct the larger axis first
        if abs(err[0]) > self.xy_tol or abs(err[1]) > self.xy_tol:
            if abs(err[0]) >= abs(err[1]):
                return AXIS_PX if err[0] > 0 else AXIS_NX
            return AXIS_PY if err[1] > 0 else AXIS_NY

        # 2) drop to the approach height
        if dz > self.z_approach:
            return AXIS_NZ

        # 3) push down into the hole; if the peg jams for a while, retry the
        #    centring step once more (converts a deadlock into a retry)
        if self.steps % self.max_hover_steps == 0 and self.steps > 0:
            if abs(err[0]) >= abs(err[1]):
                return AXIS_PX if err[0] > 0 else AXIS_NX
            return AXIS_PY if err[1] > 0 else AXIS_NY
        return AXIS_NZ
