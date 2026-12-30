"""Small-Model Harness (~26 SLOC, Hampel despike + tail FFT harmonic Ridge + AutoTuner) for ml_timeseries."""

import math
import numpy as np

from nanoheuristic.primitives import hampel_despike

PARAMS = {
    "win": 56.0,
    "reg": 0.2925,
    "damp": 0.985
}


class Forecaster:
    def forecast(self, series: np.ndarray, horizon: int = 24) -> np.ndarray:
        clean = hampel_despike(series, half_win=2, thresh=2.6)
        w = max(32, min(96, int(round(PARAMS["win"]))))
        y = clean[-w:]
        t = np.arange(w, dtype=np.float64)
        spec = np.abs(np.fft.rfft((y - y.mean()) * np.hanning(w), n=512))
        spec[:8] = 0.0
        k1 = int(np.argmax(spec))
        f1 = k1 / 512.0
        f2 = 2.0 * f1

        def _basis(tt: np.ndarray, tr: np.ndarray) -> np.ndarray:
            return np.column_stack([
                np.ones_like(tt), tr,
                np.sin(2 * math.pi * f1 * tt), np.cos(2 * math.pi * f1 * tt),
                np.sin(2 * math.pi * f2 * tt), np.cos(2 * math.pi * f2 * tt),
            ])

        B = _basis(t, t - (w - 1))
        coef = np.linalg.solve(B.T @ B + PARAMS["reg"] * np.eye(B.shape[1]), B.T @ y)
        tf = np.arange(w, w + horizon, dtype=np.float64)
        dt = np.cumsum(PARAMS["damp"] ** np.arange(1, horizon + 1))
        return _basis(tf, dt) @ coef
