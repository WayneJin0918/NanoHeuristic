"""Nano Baseline (5 SLOC): Last-value persistence forecaster."""

import numpy as np


class Forecaster:
    def forecast(self, series: np.ndarray, horizon: int = 24) -> np.ndarray:
        return np.full(horizon, float(series[-1]), dtype=np.float64)
