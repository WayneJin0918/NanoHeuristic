"""Enhanced Feature-Based Ridge Classifier for Vision-ShapeTex."""

from __future__ import annotations

import numpy as np

PARAMS = {
    "ridge_alpha": 0.060000000000000005,
    "color_weight": 0.1,
    "shape_weight": 0.6,
    "texture_weight": 0.3
}

class Classifier:
    def __init__(self) -> None:
        self.W: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def _extract_features(self, X: np.ndarray) -> np.ndarray:
        N, H, W, C = X.shape
        features = []
        for i in range(N):
            img = X[i]
            gray = img.mean(axis=2)

            color_mean = img.mean(axis=(0, 1))

            border_median = np.median(np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]))
            mask = (gray > border_median + 0.03).astype(np.float32)
            area = mask.sum() / (H * W)

            y_indices, x_indices = np.indices((H, W))
            if mask.sum() > 0:
                cy = (y_indices * mask).sum() / mask.sum()
                cx = (x_indices * mask).sum() / mask.sum()
            else:
                cy, cx = H / 2.0, W / 2.0

            r = np.sqrt((y_indices - cy)**2 + (x_indices - cx)**2)
            r_max = np.sqrt(H**2 + W**2) / 2.0
            r_norm = r / (r_max + 1e-6)

            radial_hist, _ = np.histogram(r_norm, bins=12, range=(0, 1), weights=mask)
            radial_hist = radial_hist / (mask.sum() + 1e-6)

            gy, gx = np.gradient(gray)
            grad_mag = np.sqrt(gx**2 + gy**2)

            # Angle histogram of gradients (HOG-like)
            grad_angle = np.arctan2(gy, gx)
            angle_hist, _ = np.histogram(grad_angle, bins=8, range=(-np.pi, np.pi), weights=grad_mag * mask)
            angle_hist = angle_hist / (grad_mag.sum() * mask.sum() + 1e-6)

            texture_feats = np.array([grad_mag.mean(), grad_mag.std(), area], dtype=np.float32)

            feat = np.concatenate([
                color_mean * PARAMS["color_weight"],
                radial_hist * PARAMS["shape_weight"],
                angle_hist * PARAMS["shape_weight"],
                texture_feats * PARAMS["texture_weight"]
            ])
            features.append(feat)

        return np.stack(features, axis=0)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        feats = self._extract_features(X_train)
        self.mean = feats.mean(axis=0)
        self.std = feats.std(axis=0) + 1e-5
        X = (feats - self.mean) / self.std

        num_classes = 12
        Y = np.eye(num_classes)[y_train]

        n_samples, n_features = X.shape
        XtX = X.T @ X + PARAMS["ridge_alpha"] * np.eye(n_features)
        XtY = X.T @ Y
        self.W = np.linalg.solve(XtX, XtY)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.mean is not None and self.std is not None
        feats = self._extract_features(X)
        X_norm = (feats - self.mean) / self.std
        logits = X_norm @ self.W
        return np.argmax(logits, axis=1)
