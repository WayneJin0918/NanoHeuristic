"""Nano Baseline (10 SLOC): Uncalibrated arm push toward ball + early finger close (knocks ball away)."""

import numpy as np


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        a = np.zeros(30, dtype=np.float64)
        a[0:3] = -2.0 * obs[30:33]
        a[8:25] = 0.5 if np.linalg.norm(obs[30:33]) < 0.12 else -0.3
        return np.clip(a, -1.0, 1.0)
