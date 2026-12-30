"""Nano Baseline (9 SLOC): Gentle palm cup without coordinated finger gaiting."""

import numpy as np


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        a = np.zeros(20, dtype=np.float64)
        a[2:15] = 0.15
        return a
