"""Nano Baseline (9 SLOC): Context-free stationary greedy average bandit."""

import numpy as np


class BanditPolicy:
    def reset(self, n_arms: int, dim: int) -> None:
        self.sums, self.cnts = np.zeros(n_arms), np.ones(n_arms) * 1e-3

    def act(self, context: np.ndarray, step: int) -> int:
        return step % len(self.sums) if step < len(self.sums) else int(np.argmax(self.sums / self.cnts))

    def update(self, context: np.ndarray, arm: int, reward: float, step: int) -> None:
        self.sums[arm], self.cnts[arm] = self.sums[arm] + reward, self.cnts[arm] + 1.0
