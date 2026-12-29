"""Small-Model Harness v2 (Verified Primitives + AutoTuner) for Control-PendulumCart."""

from __future__ import annotations

import numpy as np

from miniheuristic.opt.primitives import (
    smooth_blend,
    swingup_energy_control,
    upright_lqr_control,
)

PARAMS = {
    "k_e": 2.0700000000000003,
    "k_xc": 0.853875,
    "k_vc": 0.6075,
    "omega_sq": 14.7,
    "k_th": 3.4,
    "k_thd": 0.80325,
    "k_x": 0.4675,
    "k_v": 0.560625,
    "blend_lo": 0.42250000000000004,
    "blend_hi": 0.88,
    "wall_x": 1.65,
    "wall_k": 3.0
}


class Policy:
    def reset(self, info: dict) -> None:
        pass

    def act(self, obs: np.ndarray, step: int) -> float:
        x, xd, cos_th, sin_th, thd, tx, tv = obs
        u_sw = swingup_energy_control(
            x, xd, cos_th, sin_th, thd,
            k_e=PARAMS["k_e"], k_x=PARAMS["k_xc"], k_v=PARAMS["k_vc"], omega_sq=PARAMS["omega_sq"],
        )
        u_bal = upright_lqr_control(
            x, xd, sin_th, thd, tx, tv,
            k_th=PARAMS["k_th"], k_thd=PARAMS["k_thd"], k_x=PARAMS["k_x"], k_v=PARAMS["k_v"],
        )
        alpha = smooth_blend(cos_th, PARAMS["blend_lo"], PARAMS["blend_hi"])
        u = (1.0 - alpha) * u_sw + alpha * u_bal
        if abs(x) > PARAMS["wall_x"]:
            u -= np.sign(x) * PARAMS["wall_k"] * (abs(x) - PARAMS["wall_x"])
        return float(np.clip(u, -1.0, 1.0))
