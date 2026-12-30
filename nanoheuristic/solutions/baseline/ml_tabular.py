"""Nano Baseline (8 SLOC): Zero-imputed linear least-squares tabular classifier."""

import numpy as np


class TabularModel:
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        X = np.nan_to_num(X_train, nan=0.0)
        self.W = np.linalg.lstsq(X, np.eye(3)[y_train], rcond=None)[0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(np.nan_to_num(X, nan=0.0) @ self.W, axis=1)
