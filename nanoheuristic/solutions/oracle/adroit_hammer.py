"""Oracle Heuristic Policy for 26-DoF 3D MuJoCo AdroitHandHammer-v2."""

import math
import numpy as np

PARAMS = {
    "ry_grasp": -0.05,
    "wr1_grasp": 0.175,
    "wr0_lift": 0.05,
    "wr0_pre": -0.1,
    "wr0_strike": -0.46,
    "kp_z": 2.025,
    "ki_z": 1.0,
    "kd_z": 0.03,
    "kp_strike": 2.04,
    "z_bias": 0.005,
    "t_open": 11,
    "t_grasp": 12,
    "t_strike": 22
}

_FLEX = [5, 6, 7, 9, 10, 11, 13, 14, 15, 16, 18, 19, 20]
_ABD = [4, 8, 12, 17]


def _head_pos(h_pos: np.ndarray, e: np.ndarray) -> np.ndarray:
    cx, sx = math.cos(float(e[0])), math.sin(float(e[0]))
    cy, sy = math.cos(float(e[1])), math.sin(float(e[1]))
    cz, sz = math.cos(float(e[2])), math.sin(float(e[2]))
    lx, lz = -0.20, -0.04
    x1, y1 = cz * lx, sz * lx
    x2, z2 = cy * x1 + sy * lz, -sy * x1 + cy * lz
    return np.array([h_pos[0] + x2, h_pos[1] + cx * y1 - sx * z2, h_pos[2] + sx * y1 + cx * z2])


class Policy:
    def __init__(self):
        self.reset({})

    def reset(self, info: dict):
        self.phase = 0
        self.t0 = 0
        self.prev_hz = None
        self.int_z = 0.0
        self.strikes = 0

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        rx, ry = float(obs[0]), float(obs[1])
        nail_q = float(obs[26])
        palm, hamm, euler, nail = obs[33:36], obs[36:39], obs[39:42], obs[42:45]
        head = _head_pos(hamm, euler)
        v_hz = (float(head[2]) - self.prev_hz) * 100.0 if self.prev_hz is not None else 0.0
        self.prev_hz = float(head[2])

        z_off = p["z_bias"] + (0.008 if (self.strikes % 3 == 1) else (-0.008 if (self.strikes % 3 == 2) else 0.0))
        ry_g = p["ry_grasp"] if abs(float(hamm[0])) < 0.02 else float(np.clip(p["ry_grasp"] - 1.8 * float(hamm[0]), -0.28, 0.28))

        # Closed-loop Moore state transitions (wait for physical arrival/wrap under slower OOD dynamics)
        if self.phase == 0 and step - self.t0 >= int(p["t_open"]) and (
            abs(float(hamm[2]) + 0.008 - float(palm[2])) < 0.025 or step - self.t0 >= 22
        ):
            self.phase, self.t0, self.int_z = 1, step, 0.0
        elif self.phase == 1 and step - self.t0 >= int(p["t_grasp"]) and (
            float(obs[5] + obs[9] + obs[13]) > 2.1 or step - self.t0 >= 26
        ):
            self.phase, self.t0, self.int_z = 2, step, 0.0
        elif self.phase == 2:
            if nail_q >= 0.084:
                self.phase = 4
            elif float(hamm[2]) < 0.042 and float(np.linalg.norm(palm - hamm)) > 0.09 and step - self.t0 > 12:
                self.phase, self.t0, self.int_z = 0, step, 0.0
            elif (abs(float(nail[2]) + z_off - float(head[2])) < 0.016 and step - self.t0 >= 18) or (step - self.t0 >= 28):
                self.phase, self.t0 = 3, step
        elif self.phase == 3:
            if nail_q >= 0.084:
                self.phase = 4
            elif step - self.t0 >= int(p["t_strike"]):
                self.phase, self.t0 = 2, step
                self.strikes += 1
        elif self.phase == 4 and nail_q < 0.080:
            self.phase, self.t0 = 2, step
            self.strikes += 1

        if self.phase == 0:
            err_z = float(hamm[2]) + 0.008 - float(palm[2])
            u_rx = 0.4 * rx - 2.2 * err_z
            u_ry = 0.4 * ry + 1.4 * (ry_g - ry)
            wr1_des, wr0_des = p["wr1_grasp"], float(np.clip(-rx - 0.12, -0.75, 0.55))
        elif self.phase == 1:
            err_z = float(hamm[2]) - 0.005 - float(palm[2])
            u_rx = 0.4 * rx - 2.0 * err_z
            u_ry = 0.4 * ry + 1.4 * (ry_g - ry)
            wr1_des, wr0_des = p["wr1_grasp"], p["wr0_lift"]
        elif self.phase == 2:
            err_z = float(nail[2]) + z_off - float(head[2])
            self.int_z = float(np.clip(self.int_z + err_z * 0.01, -0.25, 0.25))
            u_rx = 0.4 * rx - p["kp_z"] * err_z - p["ki_z"] * self.int_z + p["kd_z"] * v_hz
            u_ry = 0.4 * ry + 1.2 * (p["ry_grasp"] - ry)
            wr1_des = p["wr1_grasp"]
            wr0_des = p["wr0_pre"] if abs(err_z) < 0.04 else p["wr0_lift"]
        elif self.phase == 3:
            err_z = float(nail[2]) + z_off - float(head[2])
            self.int_z = float(np.clip(self.int_z + err_z * 0.01, -0.25, 0.25))
            u_rx = 0.4 * rx - p["kp_z"] * err_z - p["ki_z"] * self.int_z + p["kd_z"] * v_hz
            u_ry = 0.4 * ry + p["kp_strike"] * (-0.30 - ry)
            wr1_des, wr0_des = -0.524, p["wr0_strike"]
        else:
            err_z = float(nail[2]) - float(palm[2])
            u_rx = 0.4 * rx - 1.2 * err_z
            u_ry = 0.4 * ry + 0.8 * (-0.25 - ry)
            wr1_des, wr0_des = -0.45, p["wr0_strike"]

        a = np.zeros(26, dtype=np.float64)
        a[0] = (u_rx + 0.075) / 0.325
        a[1] = u_ry / 0.30
        a[2] = (wr1_des + 0.175) / 0.35
        a[3] = (wr0_des + 0.09) / 0.70
        if self.phase == 0:
            a[_FLEX] = -1.0
            a[21:26] = (-0.2, -1.0, 0.0, 0.0, 1.0)
        else:
            a[_FLEX] = 1.0
            if self.phase >= 2:
                a[_ABD] = (0.35, 0.15, -0.15, -0.35)
            a[21:26] = (0.6, 1.0, 0.5, 0.8, -1.0)
        return np.clip(a, -1.0, 1.0)
