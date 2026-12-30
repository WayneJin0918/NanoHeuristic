"""Nano Baseline (6 SLOC): Naive torso-pitch PD for 3D MuJoCo Hopper-v5."""

import numpy as np


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        return np.clip(np.array([-2.0 * obs[1], 0.4 - obs[3], -obs[4]], dtype=np.float64), -1.0, 1.0)
