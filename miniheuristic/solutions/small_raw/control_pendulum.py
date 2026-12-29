"""Improved heuristic for Control-PendulumCart."""

from __future__ import annotations

import math

import numpy as np


class Policy:
    def reset(self, info: dict) -> None:
        pass

    def act(self, obs: np.ndarray, step: int) -> float:
        x, xd, cos_th, sin_th, thd, tx, tv = obs
        th = math.atan2(sin_th, cos_th)
        # Use simple torque proportional to angle error and velocity when trying to swing up
        if cos_th > 0.0:
            u = -10.0 * th - 3.0 * thd - 1.5 * (x - tx)
        else:
            u = 1.0 if thd > 0 else -1.0
        return float(np.clip(u, -1.0, 1.0))
