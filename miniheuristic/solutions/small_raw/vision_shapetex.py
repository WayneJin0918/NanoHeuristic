"""Optimized Classifier for Vision-ShapeTex using multi-scale grid and edge features + Ridge regression."""

from __future__ import annotations

import numpy as np


class Classifier:
    def __init__(self) -> None:
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def _extract_features(self, X: np.ndarray) -> np.ndarray:
        features = []
        for img in X:
            c_mean = img.mean(axis=(0, 1))
            c_std = img.std(axis=(0, 1))

            dx = np.abs(img[:, 1:] - img[:, :-1]).mean(axis=(0, 2))
            dy = np.abs(img[1:, :] - img[:-1, :]).mean(axis=(1, 2))
            dx2 = np.abs(img[:, 2:] - img[:, :-2]).mean(axis=(0, 2)) if img.shape[1] > 2 else dx
            dy2 = np.abs(img[2:, :] - img[:-2, :]).mean(axis=(1, 2)) if img.shape[0] > 2 else dy

            h, w, _ = img.shape
            grid_feats = []
            for k in [2, 4]:
                dh, dw = h // k, w // k
                for r in range(k):
                    for c in range(k):
                        patch = img[r*dh:(r+1)*dh, c*dw:(c+1)*dw]
                        grid_feats.append(patch.mean(axis=(0, 1)))

            feat = np.concatenate([c_mean, c_std, dx, dy, dx2, dy2] + grid_feats)
            features.append(feat)
        return np.stack(features, axis=0)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        X_feat = self._extract_features(X_train)
        X_b = np.hstack([X_feat, np.ones((len(X_feat), 1))])

        Y = np.zeros((len(y_train), 12))
        Y[np.arange(len(y_train)), y_train] = 1.0

        lam = 0.05
        XtX = X_b.T @ X_b + lam * np.eye(X_b.shape[1])
        XtY = X_b.T @ Y
        W_full = np.linalg.solve(XtX, XtY)

        self.W = W_full[:-1, :]
        self.b = W_full[-1, :]

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.b is not None
        X_feat = self._extract_features(X)
        logits = X_feat @ self.W + self.b
        return np.argmax(logits, axis=1)
