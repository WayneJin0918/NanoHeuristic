"""Small-Model Harness (~24 SLOC, Discounted Huber-Clipped LinUCB + AutoTuner) for ml_bandit."""

import math
import numpy as np

PARAMS = {
    "gamma": 0.962,
    "alpha": 0.44200000000000006,
    "reg": 0.4725
}


class BanditPolicy:
    def reset(self, n_arms: int, dim: int) -> None:
        self.A = [PARAMS["reg"] * np.eye(dim, dtype=np.float64) for _ in range(n_arms)]
        self.b = [np.zeros(dim, dtype=np.float64) for _ in range(n_arms)]

    def act(self, context: np.ndarray, step: int) -> int:
        best_a, best_u = 0, -1e9
        for a, (Aa, ba) in enumerate(zip(self.A, self.b)):
            inv_x = np.linalg.solve(Aa, context)
            theta = np.linalg.solve(Aa, ba)
            ucb = float(theta @ context) + PARAMS["alpha"] * math.sqrt(max(0.0, float(context @ inv_x)))
            if ucb > best_u:
                best_u, best_a = ucb, a
        return best_a

    def update(self, context: np.ndarray, arm: int, reward: float, step: int) -> None:
        g, r_c = PARAMS["gamma"], max(-1.6, min(1.6, reward))
        self.A[arm] = g * self.A[arm] + (1.0 - g) * PARAMS["reg"] * np.eye(len(context)) + np.outer(context, context)
        self.b[arm] = g * self.b[arm] + r_c * context
