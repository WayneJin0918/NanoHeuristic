"""Nano Baseline (8 SLOC): Raw RGB nearest class-centroid template for vision_shapetex."""

import numpy as np


class Classifier:
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        f = X_train.reshape(len(X_train), -1)
        self.c = np.stack([f[y_train == k].mean(axis=0) for k in range(12)], axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmin(((X.reshape(len(X), -1)[:, None, :] - self.c[None, :, :]) ** 2).sum(axis=2), axis=1)
