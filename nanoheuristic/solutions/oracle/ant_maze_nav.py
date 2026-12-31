"""Pure-Code Oracle for 8-DoF 3D Quadruped Walled-Labyrinth Navigation (`AntMaze_UMazeDense-v5`).

Self-contained monotonic 7-node U-corridor topological router + corridor wall-potential repulsion +
Spot-style 3D quaternion tilt-leveled holonomic diagonal trot (`ACT_MAP = (2, 4, 6, 0)`, 0 neural nets).
"""
from __future__ import annotations

import math

import numpy as np

_PHIS = (math.pi / 4.0, 3.0 * math.pi / 4.0, -3.0 * math.pi / 4.0, -math.pi / 4.0)
_ANK_SGN = (1.0, -1.0, -1.0, 1.0)
_ACT_MAP = (2, 4, 6, 0)
_CHAIN = np.array([
    [-4.0, 4.1], [0.0, 4.1], [4.15, 4.1], [4.15, 0.0], [4.15, -4.1], [0.0, -4.1], [-4.0, -4.1],
], dtype=np.float64)


class Policy:
    def reset(self, info: dict | None = None) -> None:
        self.wp_i: int | None = None
        self.gol_i: int | None = None

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        ant, xy, goal = obs[:105], obs[105:107], obs[107:109]
        if self.wp_i is None or self.gol_i is None:
            self.wp_i = int(np.argmin(np.linalg.norm(_CHAIN - xy[None], axis=1)))
            self.gol_i = int(np.argmin(np.linalg.norm(_CHAIN - goal[None], axis=1)))
            if self.gol_i != self.wp_i:
                nxt = self.wp_i + (1 if self.gol_i > self.wp_i else -1)
                seg = _CHAIN[nxt] - _CHAIN[self.wp_i]
                if float(np.dot(xy - _CHAIN[self.wp_i], seg)) > 0.15 * float(np.dot(seg, seg)):
                    self.wp_i = nxt

        same_corr = (
            (xy[1] > 3.35 and goal[1] > 3.1)
            or (xy[1] < -3.35 and goal[1] < -3.1)
            or (xy[0] > 3.35 and goal[0] > 3.1)
        )
        if same_corr or self.wp_i == self.gol_i:
            wp = goal
        else:
            if float(np.linalg.norm(xy - _CHAIN[self.wp_i])) < 0.90:
                self.wp_i += 1 if self.gol_i > self.wp_i else -1
            wp = goal if self.wp_i == self.gol_i else _CHAIN[self.wp_i]

        vx, vy = float(wp[0] - xy[0]), float(wp[1] - xy[1])
        nrm = math.hypot(vx, vy) + 1e-6
        vx, vy = vx / nrm, vy / nrm
        if xy[0] > 4.85:
            vx -= 0.8 * float(xy[0] - 4.85)
        elif xy[0] < -4.85:
            vx += 0.8 * float(-4.85 - xy[0])
        if xy[1] > 4.85:
            vy -= 0.8 * float(xy[1] - 4.85)
        elif xy[1] < -4.85:
            vy += 0.8 * float(-4.85 - xy[1])
        if xy[0] < 2.95 and abs(float(xy[1])) < 2.95:
            if abs(float(xy[1])) >= max(1.85, float(xy[0]) - 0.15):
                vy += 0.95 * (1.0 if xy[1] >= 0.0 else -1.0)
            else:
                vx += 0.95

        w, qx, qy, qz = (float(v) for v in ant[1:5])
        if 1.0 - 2.0 * (qx * qx + qy * qy) < 0.20:
            return np.array([1, 1, -1, -1, -1, 1, 1, -1] if (step % 16) < 8 else [-1, -1, 1, 1, 1, -1, -1, 1], dtype=np.float64)

        yaw = math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        up_bx, up_by = 2.0 * (qx * qz - w * qy), 2.0 * (qy * qz + w * qx)
        ang = math.atan2(vy, vx) - yaw
        psi = math.atan2(math.sin(ang), math.cos(ang))
        dx_b, dy_b = math.cos(psi), math.sin(psi)
        q_j, dq_j = ant[5:13], ant[19:27]
        ph = 2.0 * math.pi * (step % 10) / 10.0
        act = np.zeros(8, dtype=np.float64)
        for k in range(4):
            ap = ph if k in (0, 2) else (ph + math.pi)
            s_ph, c_ph = math.sin(ap), math.cos(ap)
            rx, ry = math.cos(_PHIS[k]), math.sin(_PHIS[k])
            tang, rad = dx_b * (-ry) + dy_b * rx, dx_b * rx + dy_b * ry
            tilt_ext = -0.35 * (rx * up_bx + ry * up_by)
            ai = _ACT_MAP[k]
            act[ai] = 3.8 * (0.40 * tang * c_ph - float(q_j[2 * k])) - 0.24 * float(dq_j[2 * k])
            act[ai + 1] = 4.2 * (_ANK_SGN[k] * (0.85 + tilt_ext + 0.28 * max(0.0, s_ph) - 0.28 * max(0.0, -s_ph) - 0.23 * rad * c_ph) - float(q_j[2 * k + 1])) - 0.24 * float(dq_j[2 * k + 1])
        return np.clip(act, -0.78, 0.78)
