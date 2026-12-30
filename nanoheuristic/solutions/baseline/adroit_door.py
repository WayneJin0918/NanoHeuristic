"""Nano Baseline (10 SLOC): Naive palm-to-handle approach + constant finger curl (fails to twist latch)."""

import numpy as np


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        a = np.zeros(28, dtype=np.float64)
        a[0] = -2.0 * obs[36]  # move palm toward handle depth
        a[6:23] = 0.5 if np.linalg.norm(obs[35:38]) < 0.14 else -0.4
        return np.clip(a, -1.0, 1.0)
