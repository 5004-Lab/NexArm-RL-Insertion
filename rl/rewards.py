"""Reward shaping and success criteria for the NexArm pick-and-insert task.

Reward design: **potential-based reward shaping (PBRS)** (Ng, Harada & Russell,
ICML 1999) plus one-shot milestones and a dominant terminal success bonus.

Why PBRS
--------
The first version paid a *positive static* dense reward every step
(``align + tilt + depth ≈ +3 … +9 / step``).  A policy that simply hovers and
wobbles over the hole therefore collected ``+747`` over 360 steps, while a policy
that actually finished in 180 steps got ``+409`` and the episode ended early.
PPO duly learned to hover: success collapsed from 90 % to 0 % while the return
climbed.  That is textbook reward hacking.

With a bounded potential ``Phi(s) in [0, 16]`` and a per-step reward of
``Delta Phi = Phi(s_t) - Phi(s_{t-1})``, any orbit that returns to the same state
has ``sum(Delta Phi) = 0``: hovering earns exactly nothing.  Only *progress*
towards the goal pays, and the dominant ``+50`` terminal bonus plus the ``-0.05``
per-step cost make "fast and successful" strictly better than "slow and lucky".

Budget check (matches ``configs/rl_env.yaml``):

* hover 360 steps  : ``5+5+5+14 (ΔΦ max) - 0.05*360 = +11``
* succeed in 180   : ``35 (milestones) + 50 (success) + 16 (ΔΦ) - 0.05*180 = +92``
* succeed in 150   : ``+93.5``

so the return is monotonically increasing in success rate and decreasing in
episode length — reward hacking is removed by construction, not by tuning.

All magnitudes are overridable from ``configs/rl_env.yaml`` under ``pbrs:`` and
``success:``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STAGES = ("approach", "grasp", "lift", "carry", "align", "insert", "release")

# one-shot milestone bonuses (claimed at most once per episode)
MILESTONES = {
    "grasp": 5.0,
    "lift": 5.0,
    "carry": 5.0,
    "insert": 10.0,
    "release": 10.0,
}
SUCCESS_BONUS = 50.0
STEP_COST = 0.05
DROP_PENALTY = 2.0
FORCE_FREE = 15.0
FORCE_SCALE = 0.05
UNREACHABLE_PENALTY = 0.3
PHI_CAP = 16.0


@dataclass
class StageTracker:
    """Latches one-shot stage bonuses so they can only be collected once."""

    reachable: dict = field(default_factory=dict)

    def reset(self):
        self.reachable.clear()

    def claim(self, name: str) -> bool:
        if self.reachable.get(name, False):
            return False
        self.reachable[name] = True
        return True


def _gate(x: float, tol: float) -> float:
    """Smooth 1 -> 0 gate, 1 when x=0, ~0.37 at x=tol."""
    return float(np.exp(-(x / max(tol, 1e-9)) ** 2))


class InsertionReward:
    """Potential-based staged reward with latched milestones."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.w = cfg.get("reward", {})
        self.pb = cfg.get("pbrs", {}) or {}
        self.tracker = StageTracker()
        self._prev_phi: float | None = None
        self._dropped = False

    # ------------------------------------------------------------- potential
    def phi(self, *, dist_peg: float, peg_z: float, tilt: float, err_xy: float,
            depth: float, lifted: bool, grasped: bool) -> float:
        """Bounded task potential in [0, 16].

        Before the rod is lifted the potential rewards reaching and gripping it;
        once it is airborne the first 6.0 is *locked* so that letting go of the
        grasp point cannot lose the accumulated progress, and the remaining 10.0
        tracks uprightness, transport and insertion depth.
        """
        pb = self.pb
        if not lifted:
            phi_approach = float(pb.get("phi_approach", 3.0)) * _gate(dist_peg, 0.040)
            phi_lift = 0.0
            if grasped:
                phi_lift = float(pb.get("phi_lift", 3.0)) * float(
                    np.clip((peg_z - 0.010) / 0.050, 0.0, 1.0))
            phi = phi_approach + phi_lift
        else:
            phi_tilt = float(pb.get("phi_tilt", 2.0)) * _gate(tilt, 0.35)
            phi_carry = (float(pb.get("phi_carry_far", 4.0)) * _gate(err_xy, 0.080)
                         + float(pb.get("phi_carry_near", 2.0)) * _gate(err_xy, 0.012))
            phi_depth = float(pb.get("phi_depth", 2.0)) * float(
                np.clip(depth / 0.045, 0.0, 1.0))
            phi = float(pb.get("phi_base_after_lift", 6.0)) + phi_tilt + phi_carry + phi_depth
        return float(min(phi, PHI_CAP))

    def reset(self):
        self.tracker.reset()
        self._prev_phi = None
        self._dropped = False

    # ------------------------------------------------------------------ call
    def __call__(self, *, err_xy: float, depth: float, tilt: float, force: float,
                 reachable: bool, lifted: bool, grasped: bool, inserted: bool,
                 success: bool, jaw_closed: bool,
                 dist_peg: float = 1.0, dist_lat: float = 1.0,
                 dist_vert: float = 1.0, phase: str = "insert",
                 peg_z: float | None = None, released: bool = False,
                 ) -> tuple[float, dict]:
        parts: dict[str, float] = {}
        total = 0.0

        if peg_z is None:                       # backwards compatible default
            peg_z = 0.035 + max(depth, 0.0)

        # ---- 1) potential difference ------------------------------------
        phi = self.phi(dist_peg=dist_peg, peg_z=float(peg_z), tilt=tilt,
                       err_xy=err_xy, depth=depth, lifted=lifted, grasped=grasped)
        d_phi = 0.0 if self._prev_phi is None else phi - self._prev_phi
        self._prev_phi = phi
        parts["phi"] = phi
        parts["d_phi"] = d_phi
        total += d_phi

        # ---- 2) latched milestones (never repeatable) --------------------
        # grasp needs a closed jaw; the env already guarantees bilateral contact.
        if grasped and jaw_closed and self.tracker.claim("grasp"):
            parts["m_grasp"] = MILESTONES["grasp"]
            total += MILESTONES["grasp"]
        if lifted and self.tracker.claim("lift"):
            parts["m_lift"] = MILESTONES["lift"]
            total += MILESTONES["lift"]
        if lifted and err_xy < 0.030 and self.tracker.claim("carry"):
            parts["m_carry"] = MILESTONES["carry"]
            total += MILESTONES["carry"]
        if depth >= 0.030 and self.tracker.claim("insert"):
            parts["m_insert"] = MILESTONES["insert"]
            total += MILESTONES["insert"]
        if released and depth >= 0.030 and self.tracker.claim("release"):
            parts["m_release"] = MILESTONES["release"]
            total += MILESTONES["release"]

        # ---- 3) dominant terminal success -------------------------------
        if success:
            parts["success"] = SUCCESS_BONUS
            total += SUCCESS_BONUS

        # ---- 4) strict negative costs -----------------------------------
        parts["step"] = -STEP_COST
        total -= STEP_COST

        # dropped after a successful lift -> one-shot penalty
        if lifted and depth < 0.005 and float(peg_z) < 0.025 and not self._dropped:
            self._dropped = True
            parts["drop"] = -DROP_PENALTY
            total -= DROP_PENALTY

        if force > FORCE_FREE:
            pen = FORCE_SCALE * (force - FORCE_FREE)
            parts["force"] = -pen
            total -= pen

        if not reachable:
            parts["unreachable"] = -UNREACHABLE_PENALTY
            total -= UNREACHABLE_PENALTY

        return float(total), parts


# ------------------------------------------------------------------ success
def check_success(*, err_xy: float, tilt: float, depth: float, force: float,
                  released: bool, peg_settled: bool, cfg: dict) -> tuple[bool, dict]:
    """Success needs real insertion, sane pose, no excessive force and (optionally)
    the peg staying put after release."""
    s = cfg["success"]
    aligned = err_xy < s["xy_tol"]
    upright = tilt < np.deg2rad(s["tilt_tol_deg"])
    deep = depth >= s["depth_min"]
    gentle = force < s["force_max"]
    ok = aligned and upright and deep and gentle
    if s.get("require_release", True):
        ok = ok and released and peg_settled
    return bool(ok), {
        "aligned": aligned, "upright": upright, "deep": deep,
        "gentle": gentle, "released": released, "settled": peg_settled,
    }
