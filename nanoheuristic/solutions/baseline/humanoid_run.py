"""Nano Baseline (188 B): Open-Loop Sine Hip Oscillation on 17-DoF 3D Humanoid-v5."""
import math
import numpy as np


class Policy:
    def act(self, obs, step):
        a = -0.15 * obs[5:22]
        s = 0.22 * math.sin(step * 0.25)
        a[5], a[9] = s, -s
        return np.clip(a, -0.4, 0.4)
