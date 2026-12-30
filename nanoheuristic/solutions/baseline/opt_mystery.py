"""Nano Baseline (5 SLOC): Vanilla fixed-step SGD `dw = -0.008 * grad`."""

import numpy as np


class Optimizer:
    def step(self, grad: np.ndarray, t: int) -> np.ndarray:
        return -0.008 * grad
