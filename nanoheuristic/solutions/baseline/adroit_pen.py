"""Nano Baseline (9 SLOC): Static finger cradle + wrist nudge toward target orientation."""

import numpy as np


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        a = np.full(24, -0.15, dtype=np.float64)
        a[0:2] = 1.2 * obs[42:44]
        return np.clip(a, -1.0, 1.0)
