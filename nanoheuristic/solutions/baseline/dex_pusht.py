"""Nano Baseline (13 SLOC): Straight behind-CoM push toward goal (no orbiting or torque lever)."""

import math
import numpy as np


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        px, py, _, _, bx, by, _, _, gx, gy, _, _ = obs
        dx, dy = gx - bx, gy - by
        d = math.hypot(dx, dy) + 1e-6
        tx, ty = bx - 0.14 * (dx / d), by - 0.14 * (dy / d)
        return np.clip(np.array([3.0 * (tx - px), 3.0 * (ty - py)]), -1.0, 1.0)
