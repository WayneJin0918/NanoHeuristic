"""Nano Baseline (6 SLOC): Raw pixel L2 1-nearest-neighbor for 20-way 1-shot glyph recognition."""

import numpy as np


class OneShotClassifier:
    def predict_episode(self, support: np.ndarray, queries: np.ndarray) -> np.ndarray:
        s, q = support.reshape(20, -1), queries.reshape(len(queries), -1)
        return np.argmin(((q[:, None, :] - s[None, :, :]) ** 2).sum(axis=2), axis=1)
