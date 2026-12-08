"""Full-task scripted expert for the 220-degree annular-sector workspace.

The policy only emits actions through ``env.step(action)`` -- it never touches
the simulator state, never welds, never teleports.  All geometry is handled in
the arm's local cylindrical frame ``(r, az, z)`` so the same code works at any
bearing from -110 to +110 degrees:

    stage 0  arc approach at high altitude (z=carry_z), clear of the tube
    stage 1  descend while pitching the wrist down to horizontal
    stage 2  fine alignment on the rod, close the jaws
    stage 3  lift clear of the bench, then lift + pitch up together
    stage 4  arc carry over the hole, slow descend, never retract once in
    stage 5  release and hold

Action layout (matches NexArmPickInsertEnv):
    a[0] = d(r)   / ACTION_R      a[3] = yaw  (unused, kept 0)
    a[1] = d(az)  / ACTION_AZ     a[4] = pitch rate
    a[2] = d(z)   / ACTION_Z      a[5] = grip (+1 close, -1 open)
"""

from __future__ import annotations

import numpy as np

ACTION_CLIP = 1.0


def _cyl(p):
    return float(np.hypot(p[0], p[1])), float(np.arctan2(p[1], p[0]))


def _wrap(d):
    """Azimuth difference; the joint is limited to +-2.09 rad so no wrap."""
    return float(d)


class RuleFullTaskPolicy:
    """Deterministic six-stage expert, polar coordinates, pure env.step()."""

    def __init__(self, *, carry_z: float = 0.205, insert_z: float = 0.100,
                 grasp_z: float = 0.017, prelift_z: float = 0.052,
                 home_z: float = 0.165):
        self.carry_z = carry_z
        self.insert_z = insert_z
        self.grasp_z = grasp_z
        self.prelift_z = prelift_z
        self.home_z = home_z
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self.stage = 0
        self._released = False
        self._inserting = False
        self._hold = 0

    # ------------------------------------------------------------------
    @staticmethod
    def _gain(err: float, step: float) -> float:
        """Proportional action with a floor so tiny errors still move."""
        if abs(err) < 1e-9:
            return 0.0
        return float(np.clip(err / step, -1.0, 1.0))

    def act(self, obs=None, env=None):
        if env is None:
            raise ValueError("RuleFullTaskPolicy.act requires env=env")

        # -- released: hold still, jaws open, top of act() ---------------
        if self._released:
            self._hold += 1
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

        st = env
        gc, _ = st.kin.fk_grasp(st.data.qpos[:5])
        tip = st.kin.current_tip()
        hole = st.hole_center
        pg = st.data.site_xpos[st.model.site("peg_grasp").id].copy()

        r_gc, az_gc = _cyl(gc)
        r_pg, az_pg = _cyl(pg)
        r_tip, az_tip = _cyl(tip)
        r_hole, az_hole = _cyl(hole)

        pitch = float(st._pitch)
        grasped = bool(st._grasped)
        depth = float(st._depth())
        err_xy = float(np.linalg.norm((hole - tip)[:2]))

        a = np.zeros(6)
        a[5] = 1.0            # default: keep the jaws commanded closed once we own the rod

        # ---------------------------------------------------------------
        # stage 0 -- arc approach at high altitude
        # ---------------------------------------------------------------
        if self.stage == 0:
            a[5] = -1.0
            a[4] = self._gain(0.0 - pitch, 0.12)
            dr = r_pg - r_gc
            daz = _wrap(az_pg - az_gc)
            dz = self.carry_z - gc[2]
            a[0] = self._gain(dr, 0.010)
            a[1] = self._gain(daz, 0.055)
            a[2] = self._gain(dz, 0.010)
            if abs(dr) < 0.008 and abs(daz) < 0.05 and abs(dz) < 0.010:
                self.stage = 1
            return a

        # ---------------------------------------------------------------
        # stage 1 -- descend + pitch down together
        # ---------------------------------------------------------------
        # The wrist limit q4 = pitch - (q2+q3) means a horizontal tool is ONLY
        # reachable at low altitude; commanding pitch=pi/2 while still at
        # z=0.16 saturates q4 and the arm freezes.  So pitch is slaved to the
        # measured height instead of being integrated on its own.
        if self.stage == 1:
            # Synchronous descend + pitch-down -- the exact inverse of the
            # stage-3 flip.  A vertical-only descent (the earlier stage 1a) is
            # NOT reachable at low z because q4 = pitch-(q2+q3) saturates, and
            # _apply_action then locks the arm in place (0.19 mm/step creep).
            a[5] = -1.0
            frac = float(np.clip(pitch / (0.5 * np.pi), 0.0, 1.0))
            z_tgt = self.carry_z - frac * (self.carry_z - self.prelift_z)
            a[2] = self._gain(z_tgt - gc[2], 0.010)
            a[4] = 0.50
            a[0] = self._gain(r_pg - r_gc, 0.010)
            a[1] = self._gain(_wrap(az_pg - az_gc), 0.055)
            if pitch >= (0.5 * np.pi) - 0.06 and abs(gc[2] - self.prelift_z) < 0.012:
                self.stage = 2
            return a

        # ---------------------------------------------------------------
        # stage 2 -- fine alignment, descend onto the rod, close
        # ---------------------------------------------------------------
        if self.stage == 2:
            # keep the jaws OPEN while descending onto the rod; closing early
            # made the fingers land on the rod's top face and stall at z=32 mm
            a[4] = self._gain(0.5 * np.pi - pitch, 0.12)
            dr = r_pg - r_gc
            arc = r_gc * _wrap(az_pg - az_gc)
            a[0] = self._gain(dr, 0.006)
            a[1] = self._gain(_wrap(az_pg - az_gc), 0.030)
            a[2] = self._gain(self.grasp_z - gc[2], 0.008)
            aligned = abs(dr) < 0.005 and abs(arc) < 0.005
            if aligned and gc[2] < 0.022:
                a[5] = 1.0          # close only once we straddle the rod
            else:
                a[5] = -1.0
            if grasped:
                self.stage = 3
            return a

        # ---------------------------------------------------------------
        # stage 3 -- lift straight, then lift + pitch together
        # ---------------------------------------------------------------
        if self.stage == 3:
            if pitch > 1.45 and gc[2] < 0.048:
                a[2] = self._gain(self.prelift_z - gc[2], 0.010)
                a[4] = 0.0
                return a
            # exact inverse of the stage-1 descend+pitch: keep the SAME rate
            # (-0.50 rad/step) or the rod spins inside the fingers (41 deg tilt)
            frac = float(np.clip(1.0 - pitch / (0.5 * np.pi), 0.0, 1.0))
            z_tgt = 0.050 + frac * (self.carry_z - 0.050)
            a[2] = self._gain(z_tgt - gc[2], 0.010)
            a[4] = -0.50
            if pitch <= 0.06:
                self.stage = 4
            return a

        # ---------------------------------------------------------------
        # stage 4 -- arc carry, align over the hole, descend, insert
        # ---------------------------------------------------------------
        if self.stage == 4:
            a[4] = self._gain(0.0 - pitch, 0.12)
            dr = r_hole - r_tip
            daz = _wrap(az_hole - az_tip)
            a[0] = self._gain(dr, 0.006)
            a[1] = self._gain(daz, 0.030)
            if not self._inserting:
                a[2] = self._gain(self.carry_z - gc[2], 0.010)
                if err_xy < 0.0035:
                    self._inserting = True
            else:
                a[2] = -0.45                      # slow, never retract
            if depth >= 0.042 and err_xy < 0.0045:
                self._released = True
                self.stage = 5
                return np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
            return a

        # stage 5 -- parked after release
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
