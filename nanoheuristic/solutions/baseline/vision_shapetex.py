"""Baseline-Naive heuristic for Vision-ShapeTex: nearest class-mean raw image template."""

from __future__ import annotations

import numpy as np


class Classifier:
    def __init__(self) -> None:
        self.centroids: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        flat = X_train.reshape(len(X_train), -1)
        self.centroids = np.stack([flat[y_train == c].mean(axis=0) for c in range(12)], axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.centroids is not None
        flat = X.reshape(len(X), -1)
        dists = ((flat[:, None, :] - self.centroids[None, :, :]) ** 2).sum(axis=2)
        return np.argmin(dists, axis=1)
