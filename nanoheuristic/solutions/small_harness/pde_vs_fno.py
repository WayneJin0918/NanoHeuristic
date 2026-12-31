"""Evolved Small-Model Harness Solution: Conservative Upwind Godunov Burgers Shock-Capturing Scheme."""

from __future__ import annotations

import numpy as np

PARAMS = {"steps": 240}


class PdeSolver:
    def solve(self, u0_batch: np.ndarray, nu_batch: np.ndarray) -> np.ndarray:
        u = u0_batch.astype(np.float64).copy()
        dx = 2.0 * np.pi / u.shape[1]
        n_st = int(PARAMS["steps"])
        dt = 0.85 / n_st
        for _ in range(n_st):
            ul, ur = u, np.roll(u, -1, axis=1)
            fl, fr = 0.5 * ul * ul, 0.5 * ur * ur
            alpha = np.maximum(np.abs(ul), np.abs(ur))
            f_half = 0.5 * (fl + fr) - 0.5 * alpha * (ur - ul)
            adv = -(f_half - np.roll(f_half, 1, axis=1)) / dx
            diff = nu_batch[:, None] * (np.roll(u, -1, 1) - 2.0 * u + np.roll(u, 1, 1)) / (dx * dx)
            u = u + dt * (adv + diff)
        return u.astype(np.float32)
