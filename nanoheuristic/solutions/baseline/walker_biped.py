"""Nano Baseline (189 B): Alternating Sine Leg PD on Walker2d-v5."""
import math
import numpy as np


class Policy:
    def act(self, obs, step):
        s = 0.4 * math.sin(step * 0.2)
        return np.clip(np.array([s, -0.2, 0.0, -s, -0.2, 0.0]) - 0.5 * obs[2:8], -1.0, 1.0)
