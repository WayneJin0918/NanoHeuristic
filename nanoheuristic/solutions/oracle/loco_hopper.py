"""Oracle Heuristic: Load-Adaptive Raibert Cyclic Hopper with Integral Pitch & Height Guard for Hopper-v5."""

from __future__ import annotations

import math
import numpy as np

PARAMS = {
    "period": 42.58,
    "p_bias": 0.0345,
    "kv_p": 0.0272,
    "v_tgt": 1.82,
    "kp_p": 3.85,
    "kd_p": 0.90,
    "ki_p": 0.45,
    "leg_amp": 0.18,
    "ft_amp": 0.765,
}


class Policy:
    def __init__(self) -> None:
        self.reset({})

    def reset(self, info: dict) -> None:
        self.int_p = 0.0

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        z, pitch, th, leg, foot, vx, vz, vp, vth, vleg, vfoot = (float(v) for v in obs)
        ph = 2.0 * math.pi * step / p["period"]
        s_ph, c_ph = math.sin(ph), math.cos(ph)

        p_des = max(-0.04, min(0.085, p["p_bias"] + p["kv_p"] * (p["v_tgt"] - vx)))
        p_err = pitch - p_des
        self.int_p = float(np.clip(0.98 * self.int_p + 0.02 * p_err, -0.06, 0.06))

        # Emergency anti-topple margin guard near +-0.20 healthy angle boundary
        edge_guard = -5.5 * (pitch - math.copysign(0.11, pitch)) if abs(pitch) > 0.11 else 0.0
        u_th = -p["kp_p"] * p_err - p["ki_p"] * self.int_p - p["kd_p"] * vp + 0.11 * c_ph - 0.8 * (th + 0.15) - 0.12 * vth + edge_guard
        sag_boost = max(0.0, (1.19 - z) * 4.5) if vz < 0.1 else 0.0
        u_leg = 3.2 * (-0.22 + p["leg_amp"] * s_ph - leg) - 0.22 * vleg + (0.68 + sag_boost if (s_ph > 0.14 and z < 1.245) else sag_boost)
        u_ft = 18.8 * (p["ft_amp"] * s_ph - 0.5 * (pitch + th + leg) - foot) - 0.18 * vfoot + 3.88 * p_err
        return np.clip(np.array([u_th, u_leg, u_ft], dtype=np.float64), -1.0, 1.0)
