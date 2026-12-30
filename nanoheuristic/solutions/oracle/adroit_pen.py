"""Oracle Heuristic: Gain-Margin-Hardened Riemannian S^2 Geodesic PID + Stall-Integral Trim for 24-DoF Adroit Pen."""

from __future__ import annotations

import math

import numpy as np

PARAMS = {
    "k_geo": 1.0,
    "k_err": 1.0,
    "k_w": 0.15,
    "k_pe": 15.0,
    "k_ig": 0.198,
    "k_ip": 0.298,
    "i_leak": 0.95,
    "st_gain": 0.65,
    "drop_z": 0.185,
    "drop_boost": 26.0,
    "drop_curl": 0.55,
}

# 12 anatomical synergies (WR1,WR0,FF,MF,RF,LF4,LF,ABD,TH4,TH3,TH2,TH10) x 14 geometric features
_K = np.array([
    [-0.461, -0.094, -0.154, +0.200, -0.054, -0.069, +0.040, +0.019, -0.466, -0.016, +0.034, -0.004, -0.145, -0.372],
    [-0.330, -0.407, +0.485, +0.229, +0.372, +0.620, +0.105, -0.131, -0.081, +0.161, -0.086, +0.284, +0.126, +0.233],
    [+0.337, -0.346, +0.461, +0.195, +0.022, -0.132, -0.154, -0.097, -0.142, -0.294, +0.131, +0.000, -0.134, -0.082],
    [+0.002, -0.016, +0.239, +0.213, -0.120, -0.077, +0.087, -0.119, +0.046, +0.133, -0.090, +0.069, +0.224, +0.123],
    [-0.057, -0.069, +0.147, +0.391, +0.035, +0.119, +0.167, +0.133, -0.083, +0.061, +0.127, +0.046, -0.140, +0.204],
    [+0.267, -0.368, -0.093, +0.070, +0.016, -0.003, -0.069, -0.346, +0.258, +0.427, +0.218, +0.224, -0.058, +0.316],
    [+0.340, -0.205, +0.060, +0.170, +0.353, +0.129, +0.030, +0.346, -0.056, -0.203, +0.301, -0.840, +0.102, +0.104],
    [-0.774, -0.065, -0.131, -0.045, -0.085, +0.003, +0.275, +0.020, +0.095, +0.456, -0.019, -0.146, -0.006, +0.206],
    [-0.040, -0.097, -0.337, -0.218, -0.275, +0.153, +0.050, -0.212, -0.146, +0.735, +0.198, +0.463, +0.255, +0.034],
    [-0.316, +0.151, -0.249, +0.077, +0.045, -0.276, -0.017, -0.160, +0.504, +0.163, +0.407, -0.606, -0.002, -0.564],
    [+0.146, -0.297, -0.031, -0.438, +0.074, +0.424, +0.148, +0.206, +0.245, +0.092, +0.307, +0.111, -0.113, +0.247],
    [+0.237, +0.274, +0.196, +0.368, +0.072, -0.065, -0.261, +0.066, -0.062, -0.064, -0.295, -0.073, +0.063, -0.065],
], dtype=np.float64)


class Policy:
    def __init__(self) -> None:
        self.reset({})

    def reset(self, info: dict) -> None:
        self.int_geo = np.zeros(3, dtype=np.float64)
        self.int_pe = np.zeros(3, dtype=np.float64)
        self.st_geo = np.zeros(3, dtype=np.float64)
        self.st_err = np.zeros(3, dtype=np.float64)
        self.best_dot = -1.0
        self.no_prog = 0
        self.succ_cnt = 0

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        ori, des = obs[33:36], obs[36:39]
        dot = float(np.clip(np.dot(ori, des), -1.0, 1.0))
        cr = np.cross(ori, des)
        cn = float(np.linalg.norm(cr))
        geo = (math.acos(dot) / cn) * cr if cn > 1e-5 else np.zeros(3)
        err = des - ori
        w = np.clip(obs[30:33] * p["k_w"], -1.5, 1.5)
        pe = np.clip(obs[39:42] * p["k_pe"], -1.5, 1.5)

        if dot > 0.95:
            self.succ_cnt += 1
        if dot > self.best_dot + 0.006:
            self.best_dot, self.no_prog = dot, 0
        else:
            self.no_prog += 1

        lk = p["i_leak"]
        self.int_geo = np.clip(lk * self.int_geo + (1.0 - lk) * geo, -1.2, 1.2)
        self.int_pe = np.clip(lk * self.int_pe + (1.0 - lk) * pe, -1.2, 1.2)

        # Post-flip steady-state anti-windup trim if alignment plateaus below 0.95
        if step >= 72 and self.succ_cnt < 5 and 0.40 < dot < 0.951 and self.no_prog >= 14:
            self.st_geo = np.clip(0.985 * self.st_geo + 0.05 * geo, -0.9, 0.9)
            self.st_err = np.clip(0.985 * self.st_err + 0.05 * err, -0.9, 0.9)
        elif dot <= 0.30:
            self.st_geo *= 0.90
            self.st_err *= 0.90

        sg = p["st_gain"]
        g_eff = p["k_geo"] * geo + p["k_ig"] * self.int_geo + 0.35 * sg * self.st_geo
        e_eff = p["k_err"] * err + 0.35 * sg * self.st_err
        p_eff = pe + p["k_ip"] * self.int_pe

        feat = np.array([
            1.0, 1.0 - dot, g_eff[0], g_eff[1], g_eff[2],
            e_eff[0], e_eff[1], e_eff[2],
            w[0], w[1], w[2], p_eff[0], p_eff[1], p_eff[2],
        ], dtype=np.float64)
        s = _K @ feat
        s[0] += -0.30 * sg * self.st_geo[2] - 0.30 * sg * self.st_err[0]
        s[1] += -0.50 * sg * self.st_err[1] - 0.38 * sg * self.st_err[0]
        s[7] += -0.60 * sg * self.st_err[0] - 0.35 * sg * self.st_geo[1]
        s[8] += 0.38 * sg * self.st_geo[1]

        if obs[26] < p["drop_z"]:
            boost = (p["drop_z"] - float(obs[26])) * p["drop_boost"]
            s[1] += boost
            s[2:7] += p["drop_curl"] * min(1.0, boost)

        a = np.zeros(24, dtype=np.float64)
        a[0], a[1] = s[0], s[1]
        a[2], a[3], a[4], a[5] = s[7], s[2], 0.8 * s[2], 0.4 * s[2]
        a[6], a[7], a[8], a[9] = 0.5 * s[7], s[3], 0.8 * s[3], 0.4 * s[3]
        a[10], a[11], a[12], a[13] = -0.5 * s[7], s[4], 0.8 * s[4], 0.4 * s[4]
        a[14], a[15], a[16], a[17], a[18] = s[5], -s[7], s[6], 0.8 * s[6], 0.4 * s[6]
        a[19], a[20], a[21], a[22], a[23] = s[8], s[9], s[10], s[11], s[11]
        return np.clip(a, -1.0, 1.0)
