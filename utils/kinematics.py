"""Differentiable kinematics utilities for the NexArm (4-DoF arm + tool roll + gripper).

NexArm is *not* a 6-DoF industrial manipulator: joint1 is base yaw (-Z) and
joint2/3/4 are three co-planar pitch joints (+Y), while joint5 is tool roll and
the 6th servo actuates the parallel gripper.  Keeping the gripper horizontal
(so a grasped cylinder stays vertical) reduces pitch orientation to the exact
algebraic constraint q4 = -(q2 + q3), leaving three unknowns (q1, q2, q3) for
a 3-D Cartesian position target.

All forward kinematics and Jacobians are evaluated on a private scratch MjData
so IK solving never perturbs the live physics state.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

WORLD_Z = np.array([0.0, 0.0, 1.0])
# Nominal vertical distance from grasp_center (jaw pad centre) down to peg_tip
# when grasping the 100 mm peg at z = 0.082 m on the table.
DEFAULT_GRASP_HEIGHT_ON_PEG = 0.082


@dataclass
class IKResult:
    q: np.ndarray          # joint positions q1..q5 (gripper joints untouched)
    pos_err: float         # metres
    axis_err: float        # radians, angle between tool z axis and world z
    iters: int
    converged: bool


class NexArmKinematics:
    """FK / Jacobian / damped-least-squares IK on a compiled MuJoCo model."""

    JOINT_LIMITS = np.array([[-2.09, 2.09]] * 5)

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData | None = None):
        self.model = model
        self.sim = data if data is not None else mujoco.MjData(model)
        self._scratch = mujoco.MjData(model)
        self.data = self._scratch
        self.gripper_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper_link")
        self.peg_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "peg")
        self.tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "peg_tip")
        self.grasp_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grasp_center")
        self.dofs = np.arange(5)

    # ------------------------------------------------------------------ FK ---
    def set_q(self, q: np.ndarray) -> None:
        self.data.qpos[:5] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def fk_grasp(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (grasp_center world pos, gripper rotation matrix)."""
        self.set_q(q)
        pos = self.data.site_xpos[self.grasp_sid].copy()
        rot = self.data.xmat[self.gripper_bid].reshape(3, 3).copy()
        return pos, rot

    def fk(self, q: np.ndarray, grasp_z_offset: float = DEFAULT_GRASP_HEIGHT_ON_PEG) -> tuple[np.ndarray, np.ndarray]:
        """Return nominal (peg_tip world pos, gripper rotation matrix) for a held vertical peg."""
        pos, rot = self.fk_grasp(q)
        tip = pos - rot @ np.array([0.0, 0.0, grasp_z_offset])
        return tip, rot

    def jacobian(self) -> tuple[np.ndarray, np.ndarray]:
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jp, jr, self.grasp_sid)
        return jp[:, self.dofs], jr[:, self.dofs]

    # ------------------------------------------------------------------ IK ---
    def _fk_grasp_pitch(self, q123: np.ndarray, pitch: float = 0.0) -> np.ndarray:
        """Grasp-center FK with tool pitch constraint q2 + q3 + q4 = pitch."""
        q = np.array([q123[0], q123[1], q123[2], pitch - (q123[1] + q123[2]), 0.0])
        self.data.qpos[:5] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.grasp_sid].copy()

    def solve_grasp_center(
        self,
        target: np.ndarray,
        q_init: np.ndarray,
        *,
        pitch: float = 0.0,
        iters: int = 80,
        tol_pos: float = 2e-4,
        accept_pos: float = 2e-3,
        damping: float = 8e-3,
        max_step: float = 0.15,
    ) -> IKResult:
        """Inverse kinematics for grasp_center at desired tool pitch (0=horizontal, +pi/2=straight down)."""
        target = np.asarray(target, dtype=float)
        q = np.array(q_init[:3], dtype=float)
        q[0] = float(np.clip(-np.arctan2(target[1], target[0]), -2.09, 2.09))

        best = None
        for it in range(1, iters + 1):
            pos = self._fk_grasp_pitch(q, pitch)
            e = target - pos
            err_p = float(np.linalg.norm(e))
            q4 = float(pitch - (q[1] + q[2]))
            valid_q4 = abs(q4) <= 2.09

            if valid_q4 and (best is None or err_p < best[0]):
                best = (err_p, it, q.copy(), q4)

            if err_p < tol_pos and valid_q4:
                q_full = np.array([q[0], q[1], q[2], q4, 0.0])
                axis = self.data.xmat[self.gripper_bid].reshape(3, 3)[:, 2]
                axis_err = float(np.arccos(np.clip(axis[2], -1.0, 1.0)))
                return IKResult(q_full, err_p, axis_err, it, True)

            jac = np.zeros((3, 3))
            eps = 1e-5
            for k in range(3):
                dq = np.zeros(3)
                dq[k] = eps
                jac[:, k] = (self._fk_grasp_pitch(q + dq, pitch) - pos) / eps

            jjt = jac @ jac.T + (damping ** 2) * np.eye(3)
            dq = jac.T @ np.linalg.solve(jjt, e)
            step = float(np.linalg.norm(dq))
            if step > max_step:
                dq *= max_step / step
            q = np.clip(q + dq, *self.JOINT_LIMITS[:3].T)

        if best is None:
            q4 = float(np.clip(pitch - (q[1] + q[2]), -2.09, 2.09))
            q_full = np.array([q[0], q[1], q[2], q4, 0.0])
            pos, rot = self.fk_grasp(q_full)
            err_p = float(np.linalg.norm(target - pos))
            axis_err = float(np.arccos(np.clip(rot[2, 2], -1.0, 1.0)))
            return IKResult(q_full, err_p, axis_err, iters, False)

        err_p, it, q_best, q4 = best
        q_full = np.array([q_best[0], q_best[1], q_best[2], q4, 0.0])
        _, rot = self.fk_grasp(q_full)
        axis_err = float(np.arccos(np.clip(rot[2, 2], -1.0, 1.0)))
        converged = (err_p < accept_pos) and (abs(q4) <= 2.09)
        return IKResult(q_full, err_p, axis_err, it, converged)

    def solve(
        self,
        target_tip: np.ndarray,
        q_init: np.ndarray,
        *,
        grasp_z_offset: float = DEFAULT_GRASP_HEIGHT_ON_PEG,
        iters: int = 80,
        tol_pos: float = 2e-4,
        accept_pos: float = 2e-3,
        damping: float = 8e-3,
        max_step: float = 0.15,
    ) -> IKResult:
        """Inverse kinematics for a desired peg_tip target when holding a vertical peg."""
        target_grasp = np.asarray(target_tip, dtype=float) + np.array([0.0, 0.0, grasp_z_offset])
        return self.solve_grasp_center(
            target_grasp,
            q_init,
            iters=iters,
            tol_pos=tol_pos,
            accept_pos=accept_pos,
            damping=damping,
            max_step=max_step,
        )

    # -------------------------------------------------------------- helpers ---
    def current_grasp_center(self) -> np.ndarray:
        mujoco.mj_kinematics(self.model, self.sim)
        return self.sim.site_xpos[self.grasp_sid].copy()

    def current_tip(self) -> np.ndarray:
        mujoco.mj_kinematics(self.model, self.sim)
        return self.sim.site_xpos[self.tip_sid].copy()

    def tool_axis(self) -> np.ndarray:
        mujoco.mj_kinematics(self.model, self.sim)
        return self.sim.xmat[self.peg_bid].reshape(3, 3)[:, 2].copy()

    def joint_positions(self) -> np.ndarray:
        return self.sim.qpos[:5].copy()
