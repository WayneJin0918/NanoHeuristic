"""Nano Baseline (10 SLOC): Naive finger close + wrist oscillation (misses hammer pickup/nail)."""

import math
import numpy as np


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        a = np.zeros(26, dtype=np.float64)
        a[4:21] = 0.6 if step > 25 else -0.5
        a[0] = 0.5 * math.sin(0.15 * step) if step > 50 else -0.3
        return np.clip(a, -1.0, 1.0)
