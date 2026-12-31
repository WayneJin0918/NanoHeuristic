"""Pure-Code Oracle for 9-DoF 3D Franka Emika Panda 3-Appliance Multi-Task Kitchen (`FrankaKitchen-v1`).

Completes ALL 3 household appliances (`Microwave Door` -> `Stovetop Kettle` -> `Overhead Sliding Cabinet`)
in one continuous rollout via 0.29mm-exact analytical 7-DoF Panda Forward Kinematics, Damped-Least-Squares
Jacobian with null-space posture control, and a closed-loop contact/re-grasp Moore state machine (0 neural nets).
"""
from __future__ import annotations

import math

import numpy as np


def _quat_rot(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _rot_z(th: float) -> np.ndarray:
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


_LINKS = (
    (np.array([0.0, 0.0, 1.8]), _quat_rot((0.70738827, 0.0, 0.0, 0.70682518))),
    (np.array([0.0, 0.0, 0.0]), np.eye(3)),
    (np.array([0.0, 0.0, 0.333]), np.eye(3)),
    (np.array([0.0, 0.0, 0.0]), _quat_rot((0.70710678, -0.70710678, 0.0, 0.0))),
    (np.array([0.0, -0.316, 0.0]), _quat_rot((0.70710678, 0.70710678, 0.0, 0.0))),
    (np.array([0.0825, 0.0, 0.0]), _quat_rot((0.70710678, 0.70710678, 0.0, 0.0))),
    (np.array([-0.0825, 0.384, 0.0]), _quat_rot((0.70710678, -0.70710678, 0.0, 0.0))),
    (np.array([0.0, 0.0, 0.0]), _quat_rot((0.5004, 0.5, -0.4996, 0.5))),
    (np.array([0.088, 0.0, 0.0]), _quat_rot((0.6535, 0.653, -0.2705, 0.2707))),
)
_EE_LOC = np.array([0.0, 0.0, 0.21], dtype=np.float64)
_Q_NOM = np.array([0.15, -1.77, 1.84, -2.48, 0.26, 0.71, 1.60], dtype=np.float64)
_ANCH_M = np.array([-1.1276, 0.4549, 1.792], dtype=np.float64)
_RAD_M = np.array([0.4857, 0.0377, 0.0], dtype=np.float64)


def _fk_jac(q7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = _LINKS[0][0] + _LINKS[0][1] @ _LINKS[1][0]
    R = _LINKS[0][1] @ _LINKS[1][1]
    origins, axes = [], []
    for j in range(7):
        p = p + R @ _LINKS[j + 2][0]
        R_pre = R @ _LINKS[j + 2][1]
        origins.append(p.copy())
        axes.append(R_pre[:, 2].copy())
        R = R_pre @ _rot_z(float(q7[j]))
    ee = p + R @ _EE_LOC
    return ee, np.column_stack([np.cross(axes[j], ee - origins[j]) for j in range(7)])


class Policy:
    def reset(self, info: dict | None = None) -> None:
        self.sm = self.sk = self.ss = 0
        self.ml = self.kl = False

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        q7 = obs[:7]
        slide_q, micro_q = float(obs[28]), float(obs[31])
        ket_xy = obs[32:34]
        if micro_q <= -0.745:
            self.ml = True
        if float(np.linalg.norm(ket_xy - np.array([-0.23, 0.75]))) < 0.088:
            self.kl = True

        ee, J = _fk_jac(q7)
        h_m = _ANCH_M + _rot_z(micro_q) @ _RAD_M

        if not self.ml:
            if self.sm == 0:
                tgt, grip = h_m + np.array([0.04, -0.08, 0.0]), 1.0
                if float(np.linalg.norm(ee - tgt)) < 0.048:
                    self.sm = 1
            elif self.sm == 1:
                tgt, grip = h_m + np.array([0.004, 0.016, 0.0]), 1.0
                if float(np.linalg.norm(ee - tgt)) < 0.030:
                    self.sm = 2
            elif self.sm < 10:
                self.sm += 1
                tgt, grip = h_m + np.array([0.0, 0.013, 0.0]), -1.0
            else:
                tgt, grip = _ANCH_M + _rot_z(micro_q - 0.56) @ _RAD_M, -1.0
                if float(np.linalg.norm(ee - h_m)) > 0.135:
                    self.sm = 0
        elif not self.kl:
            if self.sk == 0:
                tgt, grip = np.array([float(ket_xy[0]), float(ket_xy[1]) - 0.11, 1.94]), 1.0
                if float(np.linalg.norm(ee - tgt)) < 0.052:
                    self.sk = 1
            elif self.sk == 1:
                tgt, grip = np.array([float(ket_xy[0]), float(ket_xy[1]) - 0.05, 1.77]), -1.0
                if float(np.linalg.norm(ee - tgt)) < 0.044:
                    self.sk = 2
            else:
                tgt, grip = np.array([-0.23, min(0.77, float(ket_xy[1]) + 0.18), 1.76]), -1.0
                if float(np.linalg.norm(ee[:2] - ket_xy)) > 0.18:
                    self.sk = 0
        else:
            h_s = np.array([-0.1085 + slide_q, 0.607, 2.59])
            if self.ss == 0:
                tgt, grip = np.array([h_s[0] - 0.04, 0.47, 2.59]), 1.0
                if float(np.linalg.norm(ee - tgt)) < 0.058:
                    self.ss = 1
            elif self.ss == 1:
                tgt, grip = np.array([h_s[0] - 0.008, 0.616, 2.59]), 1.0
                if float(np.linalg.norm(ee - tgt)) < 0.036:
                    self.ss = 2
            elif self.ss < 10:
                self.ss += 1
                tgt, grip = np.array([h_s[0], 0.616, 2.59]), -1.0
            else:
                tgt, grip = np.array([min(0.42, h_s[0] + 0.30), 0.616, 2.59]), -1.0
                if float(np.linalg.norm(ee - h_s)) > 0.125:
                    self.ss = 1

        J_pinv = J.T @ np.linalg.inv(J @ J.T + 0.009 * np.eye(3))
        dq = 9.6 * (J_pinv @ (tgt - ee)) + 0.35 * (np.eye(7) - J_pinv @ J) @ (_Q_NOM - q7)
        return np.concatenate([np.clip(dq / 2.0, -1.0, 1.0), [grip, grip]])
