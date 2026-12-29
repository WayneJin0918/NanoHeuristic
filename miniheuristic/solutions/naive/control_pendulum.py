"""Baseline-Naive heuristic for Control-PendulumCart."""

from __future__ import annotations

import numpy as np


class Policy:
    def reset(self, info: dict) -> None:
        pass

    def act(self, obs: np.ndarray, step: int) -> float:
        x, xd, cos_th, sin_th, thd, tx, tv = obs
        if cos_th > 0.7:
            # Simple PD balance
            u = 2.0 * sin_th + 0.4 * thd + 0.3 * (x - tx)
        else:
            # Naive swing-up kick
            u = 0.7 if thd >= 0 else -0.7
        return float(np.clip(u, -1.0, 1.0))
