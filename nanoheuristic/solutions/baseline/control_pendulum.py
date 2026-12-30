"""Nano Baseline (7 SLOC): Simple local PD + bang-bang kick for control_pendulum."""

import numpy as np


class Policy:
    def act(self, obs: np.ndarray, step: int) -> float:
        x, _, ct, st, thd, tx, _ = obs
        u = (2.0 * st + 0.4 * thd + 0.3 * (x - tx)) if ct > 0.7 else (0.7 if thd >= 0 else -0.7)
        return float(np.clip(u, -1.0, 1.0))
