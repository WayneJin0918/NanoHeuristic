"""Pure-Code Oracle Optimizer (1.1 KB): Muon 3-Step Newton-Schulz + Spike-Gated Lion Sign Momentum on 76,330-Param MLP."""
from __future__ import annotations

import math
import numpy as np


def _ns3(G: np.ndarray) -> np.ndarray:
    X = G / (float(np.linalg.norm(G)) + 1e-8)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    for _ in range(3):
        X = np.float32(1.5) * X - np.float32(0.5) * (X @ X.T @ X)
    return X.T if tall else X


class Optimizer:
    def reset(self, shapes: list[tuple[int, ...]], max_steps: int) -> None:
        self.m = [np.zeros(s, dtype=np.float32) for s in shapes]
        self.ema = [None for _ in shapes]
        self.T = max_steps

    def step(self, params: list[np.ndarray], grads: list[np.ndarray], t: int) -> list[np.ndarray]:
        cos = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * t / self.T))
        out = []
        for i, (p, g_raw) in enumerate(zip(params, grads)):
            g = g_raw.astype(np.float32)
            med = float(np.median(g))
            mad = float(np.median(np.abs(g - med))) * 1.4826 + 1e-6
            g = np.clip(g, med - 4.5 * mad, med + 4.5 * mad)
            nrm = float(np.linalg.norm(g)) + 1e-8
            if self.ema[i] is None:
                self.ema[i] = nrm
            trust = 1.0 if nrm <= 2.2 * self.ema[i] else 0.35
            self.ema[i] = 0.9 * self.ema[i] + 0.1 * min(nrm, 2.0 * self.ema[i])
            gn = (g / np.float32(nrm)) * np.float32(trust)
            c = np.float32(0.88) * self.m[i] + np.float32(0.12) * gn
            self.m[i] = np.float32(0.93) * self.m[i] + np.float32(0.07) * gn
            if g.ndim == 2:
                u = _ns3(c)
                sc = math.sqrt(max(g.shape[0], g.shape[1]) / min(g.shape[0], g.shape[1])) * 0.225
                out.append(-np.float32(0.050 * cos) * (np.float32(sc) * u + np.float32(0.002) * p))
            else:
                out.append(-np.float32(0.013 * cos) * np.sign(c).astype(np.float32))
        return out
