"""Nano Baseline (176 B): Simple Sine Leg Wave on HalfCheetah-v5."""
import math
import numpy as np


class Policy:
    def act(self, obs, step):
        s = math.sin(step * 0.5)
        return np.clip(np.array([s, -s, s, -s, s, -s]) - 0.2 * obs[2:8], -1.0, 1.0)
