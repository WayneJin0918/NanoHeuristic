"""Small-Model Harness v2 (Verified Primitives + AutoTuner) for Vision-ShapeTex."""

from __future__ import annotations

import numpy as np

from miniheuristic.opt.primitives import (
    closed_form_rbf_ridge_fit,
    closed_form_rbf_ridge_predict,
    extract_invariant_shape_texture,
)

PARAMS = {
    "thresh": 0.216,
    "reg": 0.05,
    "gamma": 0.04
}


class Classifier:
    def __init__(self) -> None:
        self.model: dict | None = None

    def _featurize(self, X: np.ndarray) -> np.ndarray:
        t = float(PARAMS["thresh"])
        return np.stack([extract_invariant_shape_texture(img, thresh=t) for img in X], axis=0)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        feats = self._featurize(X_train)
        self.model = closed_form_rbf_ridge_fit(
            feats, y_train, n_classes=12, reg=float(PARAMS["reg"]), gamma=float(PARAMS["gamma"])
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        feats = self._featurize(X)
        return closed_form_rbf_ridge_predict(feats, self.model)
