"""Small+Harness (690 B): Muon Newton-Schulz + Lion Sign Momentum on Real 76,330-Param Neural Net."""
import math
import numpy as np
from nanoheuristic.primitives import newton_schulz_ortho

PARAMS = {"lr_mat": 0.048, "lr_vec": 0.012, "b1": 0.88}


class Optimizer:
    def reset(self, shapes, max_steps):
        self.m = [np.zeros(s, dtype=np.float32) for s in shapes]
        self.T = max_steps

    def step(self, params, grads, t):
        cos = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * t / self.T))
        out = []
        for i, (p, g) in enumerate(zip(params, grads)):
            gn = g / (float(np.linalg.norm(g)) + 1e-8)
            c = PARAMS["b1"] * self.m[i] + (1.0 - PARAMS["b1"]) * gn
            self.m[i] = 0.93 * self.m[i] + 0.07 * gn
            if g.ndim == 2:
                u = newton_schulz_ortho(c, steps=3).astype(np.float32)
                scale = math.sqrt(max(g.shape[0], g.shape[1]) / min(g.shape[0], g.shape[1])) * 0.22
                out.append(-PARAMS["lr_mat"] * cos * (scale * u + 0.002 * p))
            else:
                out.append(-PARAMS["lr_vec"] * cos * np.sign(c).astype(np.float32))
        return out
