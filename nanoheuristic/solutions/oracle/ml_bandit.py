"""Oracle Heuristic: Surprise-Gated Change-Point Adaptive Discounted LinUCB for ml_bandit."""

from __future__ import annotations

import math
import numpy as np

PARAMS = {"gamma": 0.968, "alpha": 0.62, "reg": 0.30, "surprise_thr": 1.65}


class BanditPolicy:
    def reset(self, n_arms: int, dim: int) -> None:
        self.k, self.d = n_arms, dim
        self.A = [PARAMS["reg"] * np.eye(dim, dtype=np.float64) for _ in range(n_arms)]
        self.b = [np.zeros(dim, dtype=np.float64) for _ in range(n_arms)]
        self.counts = np.zeros(n_arms, dtype=np.float64)
        self.err_ema = 0.22

    def act(self, context: np.ndarray, step: int) -> int:
        best_a, best_u = 0, -1e9
        for a in range(self.k):
            if self.counts[a] < 1.0:
                return a
            Aa, ba = self.A[a], self.b[a]
            theta = np.linalg.solve(Aa, ba)
            inv_x = np.linalg.solve(Aa, context)
            ucb = float(theta @ context) + PARAMS["alpha"] * math.sqrt(max(0.0, float(context @ inv_x)))
            if ucb > best_u:
                best_u, best_a = ucb, a
        return best_a

    def update(self, context: np.ndarray, arm: int, reward: float, step: int) -> None:
        p = PARAMS
        theta = np.linalg.solve(self.A[arm], self.b[arm])
        pred = float(theta @ context)
        r_clip = float(np.clip(reward, pred - 1.55, pred + 1.55))
        err = abs(reward - pred)

        # Consecutive-surprise regime-shift detector: avoids false resets on single Gaussian noise draws!
        if self.counts[arm] > 7.0 and err > p["surprise_thr"] and (reward * pred < -0.30):
            self.err_ema += 1.0
            if self.err_ema >= 2.0:
                for j in range(self.k):
                    self.A[j] = 0.35 * self.A[j] + 0.65 * p["reg"] * np.eye(self.d)
                    self.b[j] *= 0.30
                    self.counts[j] *= 0.40
                self.err_ema = 0.0
        else:
            self.err_ema = max(0.0, self.err_ema - 0.35)

        g = p["gamma"]
        for j in range(self.k):
            self.A[j] = g * self.A[j] + (1.0 - g) * p["reg"] * np.eye(self.d)
            self.b[j] *= g
            self.counts[j] *= g
        self.A[arm] += np.outer(context, context)
        self.b[arm] += r_clip * context
        self.counts[arm] += 1.0
