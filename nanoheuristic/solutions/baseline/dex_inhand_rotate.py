"""Nano Baseline (11 SLOC): Synchronous 3-finger pinch & twist (no finger gaiting)."""

import numpy as np


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        v = float(np.clip(1.5 * obs[0] - 0.2 * obs[1], -1.0, 1.0))
        return np.array([v, 0.35, v, 0.35, v, 0.35], dtype=np.float64)
