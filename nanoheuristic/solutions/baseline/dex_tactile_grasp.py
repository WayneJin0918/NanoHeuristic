"""Nano Baseline (11 SLOC): Constant medium grip force + proportional lift (no tactile reflex)."""

import numpy as np


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        lift = float(np.clip(2.0 * obs[2], -1.0, 1.0)) if obs[4] > 0.5 else 0.0
        return np.array([lift, -0.15], dtype=np.float64)
