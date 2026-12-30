"""Oracle Heuristic: Gain-Margin-Hardened 4-Pole Fourier Gait + Smooth Tactile Wrist Servo for Dactyl Cube."""

from __future__ import annotations

import math

import numpy as np

PARAMS = {
    "ccw_wrap": -2.1,
    "y_ccw": 0.872,
    "ky_ccw": 24.0,
    "per_ccw": 7.0,
    "y_cw": 0.870,
    "ky_cw": 26.0,
    "per_cw": 8.0,
    "kp_wr1": 1.25,
    "ki_wr1": 0.16,
    "kd_wr1": 0.05,
    "kp_ny": 3.2,
    "ki_ny": 0.12,
    "cap_frac": 0.85,
    "slip_boost": 0.10,
}

# 12 anatomical synergies x 6 cube-symmetric features [1, cos(4th), sin(4th), cos(wt), sin(wt), x_err]
_P_CCW = np.array([
    [+1.202, +0.006, +0.086, +0.566, +0.622, +0.376],
    [+0.792, -0.022, +0.117, +0.246, +0.103, -0.176],
    [-1.293, -0.312, -0.137, +0.059, +0.029, +0.325],
    [+0.785, -0.184, -0.404, +0.147, +0.292, +0.446],
    [+0.277, +0.854, +0.468, -0.016, -0.768, -0.307],
    [+0.835, -0.030, +0.803, -0.220, +0.225, +0.352],
    [+0.911, +0.540, +0.387, +0.097, -0.125, +0.756],
    [+1.399, -0.321, -0.341, +0.326, -0.214, -0.039],
    [-0.139, -1.247, +0.029, -1.013, -0.189, -0.721],
    [+0.185, +0.031, -0.623, +0.767, +0.762, +0.199],
    [-0.637, -0.240, +0.274, -0.027, -0.069, +0.018],
    [+0.231, -0.235, -0.602, +0.043, -0.132, -0.435],
], dtype=np.float64)

_P_CW = np.array([
    [+0.933, -0.064, +0.467, +0.513, +1.439, +0.302],
    [-0.712, -0.251, +0.429, -0.564, +0.869, +0.724],
    [+0.817, -0.629, -0.320, -0.386, +0.508, +0.608],
    [-0.178, +0.079, +0.177, -0.071, +0.868, -0.746],
    [-0.676, +0.645, +0.353, -0.028, +0.578, +0.213],
    [-0.761, +0.091, -0.341, +0.292, +0.803, +0.711],
    [-0.311, -0.100, -0.523, +0.898, +1.161, -0.003],
    [-0.881, -0.269, -0.174, -0.261, +0.136, -0.442],
    [+0.050, +0.458, +0.626, +1.264, -0.481, -0.287],
    [+1.091, -0.435, +0.350, +0.078, -0.095, +0.180],
    [+0.033, +0.318, +0.493, -0.400, -0.278, +0.062],
    [+0.590, +0.113, +0.381, +0.689, -0.190, +0.436],
], dtype=np.float64)


def _quat_err(qa: np.ndarray, qd: np.ndarray) -> tuple[float, float]:
    w1, x1, y1, z1 = float(qd[0]), float(qd[1]), float(qd[2]), float(qd[3])
    w2, x2, y2, z2 = float(qa[0]), -float(qa[1]), -float(qa[2]), -float(qa[3])
    ew = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    ex = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    ey = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    ez = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    if ew < 0.0:
        ew, ex, ey, ez = -ew, -ex, -ey, -ez
    return 2.0 * math.atan2(ez, ew), 2.0 * math.asin(min(1.0, math.hypot(ex, ey)))


class Policy:
    def __init__(self) -> None:
        self.reset({})

    def reset(self, info: dict) -> None:
        self.int_z = 0.0
        self.int_ny = 0.0

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        qa, qd = obs[156:160], obs[163:167]
        x, y = float(obs[153]), float(obs[154])
        ze, tilt = _quat_err(qa, qd)
        wz, wrj1 = float(obs[53]), float(obs[0])
        ts = obs[61:153]

        ccw_cap = max(0.0, wrj1 + 0.46) * p["cap_frac"]
        cw_cap = max(0.0, 0.12 - wrj1) * p["cap_frac"]
        if ((-cw_cap <= ze <= ccw_cap) and tilt < 0.65) or step >= 90:
            w, qx, qy, qz = (float(v) for v in qa)
            ny = 2.0 * (qy * qz - w * qx)
            self.int_ny = max(-0.25, min(0.25, self.int_ny + p["ki_ny"] * ny))
            wr0 = max(-0.35, min(0.45, 0.05 - p["kp_ny"] * ny - self.int_ny))
            lf_c = -0.60 - 0.25 * min(1.0, float(ts[59:77].sum()) / 0.4)
            th_c = -0.75 - 0.15 * min(1.0, float(ts[77:92].sum()) / 0.4)
            self.int_z = max(-0.25, min(0.25, self.int_z + p["ki_wr1"] * ze))
            tgt_wr1 = wrj1 - p["kp_wr1"] * ze - self.int_z + p["kd_wr1"] * wz
            wr1 = max(-1.0, min(1.0, (tgt_wr1 + 0.1745) / 0.3145))
            return np.array([
                wr1, wr0, 0.0, 0.04, 0.04, 0.0, 0.04, 0.04, 0.0, 0.04, 0.04,
                -0.85, -0.5, lf_c, lf_c, th_c, th_c, 0.0, 0.0, 0.0,
            ], dtype=np.float64)

        self.int_z *= 0.8
        self.int_ny *= 0.8
        go_ccw = (ze >= 0.0) or (ze < p["ccw_wrap"])
        per = p["per_ccw"] if go_ccw else p["per_cw"]
        th = 2.0 * math.atan2(float(qa[3]), float(qa[0])) + wrj1
        ph = 2.0 * math.pi * step / per
        feat = np.array([
            1.0, math.cos(4.0 * th), math.sin(4.0 * th), math.cos(ph), math.sin(ph),
            max(-1.5, min(1.5, (x - 1.006) * 40.0)),
        ], dtype=np.float64)
        s = (_P_CCW if go_ccw else _P_CW) @ feat
        s[2:8] += p["slip_boost"] * max(0.0, 1.0 - float(ts[8:92].sum()) / 0.6)
        y_ref = p["y_ccw"] if go_ccw else p["y_cw"]
        ky = p["ky_ccw"] if go_ccw else p["ky_cw"]
        wr0 = max(-0.75, min(0.30, -0.15 - ky * (y - y_ref) + 0.35 * s[0]))
        a = np.array([
            0.0, wr0, s[1], s[2], s[2], s[3], s[4], s[4], 0.5 * s[3], s[5], s[5],
            s[6], 0.5 * s[6], s[7], 0.85 * s[7], s[8], s[9], -0.5 * s[10], s[10], s[11],
        ], dtype=np.float64)
        return np.clip(a, -1.0, 1.0)
