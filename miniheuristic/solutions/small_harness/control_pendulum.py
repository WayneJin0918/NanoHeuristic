"""Robust Energy-Shaping and LQR/PD Policy for Control-PendulumCart."""

from __future__ import annotations

import numpy as np

PARAMS = {
    "k_e": 2.5,
    "k_xc": 0.4,
    "k_vc": 0.2,
    "th_thresh": 0.70,
    "k_th": 8.0,
    "k_thd": 2.0,
    "k_x": 1.5,
    "k_v": 1.0,
    "x_barrier": 2.0,
    "k_barrier": 4.0,
}

class Policy:
    def reset(self, info: dict) -> None:
        pass

    def act(self, obs: np.ndarray, step: int) -> float:
        x, xd, cos_th, sin_th, thd, tx, tv = obs

        E = 0.5 * (thd ** 2) - 19.6 * (1.0 - cos_th)

        if cos_th > PARAMS["th_thresh"]:
            u = (PARAMS["k_th"] * sin_th +
                 PARAMS["k_thd"] * thd +
                 PARAMS["k_x"] * (x - tx) +
                 PARAMS["k_v"] * (xd - tv))
        else:
            u = PARAMS["k_e"] * E * np.sign(thd * cos_th) - PARAMS["k_xc"] * (x - tx) - PARAMS["k_vc"] * xd

        if abs(x) > PARAMS["x_barrier"]:
            u -= PARAMS["k_barrier"] * np.sign(x) * (abs(x) - PARAMS["x_barrier"])

        return float(np.clip(u, -1.0, 1.0))
