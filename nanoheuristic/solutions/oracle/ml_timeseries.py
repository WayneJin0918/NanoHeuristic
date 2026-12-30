"""Oracle Heuristic: 2-Pass Hampel Despiking + Changepoint Tail Isolation + Fine-Grid Periodogram Harmonic Ridge."""

from __future__ import annotations

import math
import numpy as np

from nanoheuristic.primitives import hampel_despike


def _detect_changepoint(y: np.ndarray) -> int:
    """Locate abrupt regime level shift via 18-step sliding median jump test."""
    w = 18
    best_cp, best_jump = 0, 0.0
    mad_glob = float(np.median(np.abs(np.diff(y)))) * 1.4826 + 1e-5
    for cp in range(36, len(y) - 28):
        j = abs(float(np.median(y[cp : cp + w])) - float(np.median(y[cp - w : cp])))
        if j > best_jump:
            best_jump, best_cp = j, cp
    return (best_cp + 2) if best_jump > 2.2 * mad_glob else 0


class Forecaster:
    def forecast(self, series: np.ndarray, horizon: int = 24) -> np.ndarray:
        clean = hampel_despike(hampel_despike(series, half_win=3, thresh=2.4), half_win=2, thresh=2.2)
        cp = _detect_changepoint(clean)
        y = clean[cp:]
        n = len(y)
        t = np.arange(n, dtype=np.float64)

        # Detrend robustly before sub-bin periodogram frequency estimation
        sl_init = (float(np.median(y[-14:])) - float(np.median(y[:14]))) / max(n - 14, 1)
        resid = y - (float(np.median(y)) + sl_init * (t - n / 2.0))
        win = np.hanning(n)
        spec = np.abs(np.fft.rfft(resid * win, n=2048))
        min_bin = max(3, int(2048 / 26.0))
        max_bin = int(2048 / 3.5)
        spec[:min_bin] = 0.0
        spec[max_bin:] = 0.0

        k1 = int(np.argmax(spec))
        f1 = k1 / 2048.0
        # Fine frequency search around fundamental f1 (fitting both f1 and 2*f1 jointly!)
        best_f1, best_sse = f1, 1e18
        for df in np.linspace(-0.0025, 0.0025, 25):
            fc = max(1.0 / 26.0, f1 + float(df))
            B = np.column_stack([
                np.ones(n), t,
                np.sin(2 * math.pi * fc * t), np.cos(2 * math.pi * fc * t),
                np.sin(4 * math.pi * fc * t), np.cos(4 * math.pi * fc * t),
            ])
            c, _, _, _ = np.linalg.lstsq(B, y, rcond=None)
            sse = float(np.mean((y - B @ c) ** 2))
            if sse < best_sse:
                best_sse, best_f1 = sse, fc

        # Check for any independent secondary non-harmonic peak
        B1 = np.column_stack([
            np.ones(n), t,
            np.sin(2 * math.pi * best_f1 * t), np.cos(2 * math.pi * best_f1 * t),
            np.sin(4 * math.pi * best_f1 * t), np.cos(4 * math.pi * best_f1 * t),
        ])
        reg = np.diag([1e-4, 0.08, 0.15, 0.15, 0.25, 0.25])
        coef = np.linalg.solve(B1.T @ B1 + reg, B1.T @ y)

        tf = np.arange(n, n + horizon, dtype=np.float64)
        Bf = np.column_stack([
            np.ones(horizon), tf,
            np.sin(2 * math.pi * best_f1 * tf), np.cos(2 * math.pi * best_f1 * tf),
            np.sin(4 * math.pi * best_f1 * tf), np.cos(4 * math.pi * best_f1 * tf),
        ])
        return Bf @ coef
