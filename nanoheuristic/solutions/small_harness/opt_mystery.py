"""Small-Model Harness (~28 SLOC, Lion sign() + Muon Newton-Schulz primitive + AutoTuner) for opt_mystery."""

import math
import numpy as np

from nanoheuristic.primitives import newton_schulz_ortho

PARAMS = {"lr_mat": 0.22, "lr_vec": 0.065, "beta1": 0.88, "beta2": 0.95}


class Optimizer:
    def reset(self, shape: tuple[int, ...], max_steps: int) -> None:
        self.m = np.zeros(shape, dtype=np.float64)
        self.T = max_steps

    def step(self, grad: np.ndarray, t: int) -> np.ndarray:
        p = PARAMS
        mad = float(np.median(np.abs(grad))) * 1.4826 + 1e-8
        gc = np.clip(grad, -4.0 * mad, 4.0 * mad)
        gn = gc / (math.sqrt(float(np.mean(gc * gc))) + 1e-10)
        c = p["beta1"] * self.m + (1.0 - p["beta1"]) * gn
        self.m = p["beta2"] * self.m + (1.0 - p["beta2"]) * gn
        cos_d = 0.5 * (1.0 + math.cos(math.pi * t / max(self.T, 1)))
        if grad.ndim == 2:
            return -(p["lr_mat"] * (0.15 + 0.85 * cos_d)) * newton_schulz_ortho(c, steps=3)
        return -(p["lr_vec"] * (0.12 + 0.88 * cos_d)) * np.sign(c)
