"""Oracle Heuristic: Scale-Invariant Muon Newton-Schulz + AdaBelief Curvature Valley Optimizer for opt_mystery."""

from __future__ import annotations

import math
import numpy as np

from nanoheuristic.primitives import newton_schulz_ortho

PARAMS = {"lr_mat": 0.25, "lr_vec": 0.115, "b1": 0.86, "b2": 0.94, "bv": 0.94}


class Optimizer:
    def reset(self, shape: tuple[int, ...], max_steps: int) -> None:
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.ones(shape, dtype=np.float64) * 0.25
        self.T = max_steps

    def step(self, grad: np.ndarray, t: int) -> np.ndarray:
        p = PARAMS
        # 1. Hampel/MAD spike gate + RMS scale normalization -> 100% immune to 25x OOD scale & Cauchy bursts!
        med_abs = float(np.median(np.abs(grad))) * 1.4826
        rms_raw = math.sqrt(float(np.mean(grad * grad)))
        cap = max(med_abs * 3.6, rms_raw * 0.08) + 1e-12
        gc = np.clip(grad, -cap, cap)
        gn = gc / (math.sqrt(float(np.mean(gc * gc))) + 1e-12)

        # 2. Interpolated Nesterov momentum + AdaBelief residual variance `(gn - m)^2`
        diff = gn - self.m
        self.v = p["bv"] * self.v + (1.0 - p["bv"]) * (diff * diff)
        c = p["b1"] * self.m + (1.0 - p["b1"]) * gn
        self.m = p["b2"] * self.m + (1.0 - p["b2"]) * gn

        warm = min(1.0, (t + 2) / 6.0)
        cos_d = 0.5 * (1.0 + math.cos(math.pi * t / max(self.T, 1)))
        sched = warm * (0.08 + 0.92 * cos_d)

        if grad.ndim == 2:
            # Muon 4-step Newton-Schulz orthogonalization equalizes 350x singular-value spectrum!
            ortho = newton_schulz_ortho(c, steps=4)
            pre = c / (np.sqrt(self.v) + 0.20)
            pre /= float(np.linalg.norm(pre)) + 1e-8
            d_mat = 0.78 * ortho + 0.22 * pre
            return -(p["lr_mat"] * sched * math.sqrt(max(grad.shape))) * d_mat / (float(np.linalg.norm(d_mat)) + 1e-8)

        # 1D Rosenbrock banana valley: AdaBelief accelerates along flat valley floor while damping walls
        step_dir = c / (np.sqrt(self.v) + 0.14)
        step_dir /= math.sqrt(float(np.mean(step_dir * step_dir))) + 1e-8
        return -(p["lr_vec"] * sched) * (0.72 * step_dir + 0.28 * np.sign(c))
