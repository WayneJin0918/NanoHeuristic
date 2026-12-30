"""Nano Baseline (8 SLOC): Per-pixel raw RGB nearest class-mean segmenter."""

import numpy as np


class Segmenter:
    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> None:
        self.means = np.stack([X_train[Y_train == c].mean(axis=0) for c in range(5)], axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmin(((X[..., None, :] - self.means) ** 2).sum(axis=-1), axis=-1)
