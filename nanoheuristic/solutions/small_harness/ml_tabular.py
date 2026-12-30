"""Small-Model Harness (~24 SLOC, RankGauss quantiles + pairwise products + Ridge + AutoTuner) for ml_tabular."""

import numpy as np

from nanoheuristic.primitives import rank_gauss_fit_transform

PARAMS = {
    "reg": 24.3
}


def _expand(Z: np.ndarray) -> np.ndarray:
    pairs = [Z[:, i] * Z[:, j] for i in range(8) for j in range(i + 1, 8)]
    return np.column_stack([np.ones(len(Z)), Z, np.abs(Z[:, :8]), *pairs])


class TabularModel:
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.X_ref = X_train.copy()
        Z = rank_gauss_fit_transform(X_train)
        F = _expand(Z)  # type: ignore[arg-type]
        Y = np.eye(3, dtype=np.float64)[y_train]
        self.W = np.linalg.solve(F.T @ F + PARAMS["reg"] * np.eye(F.shape[1]), F.T @ Y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        _, Z_ev = rank_gauss_fit_transform(self.X_ref, X)  # type: ignore[misc]
        return np.argmax(_expand(Z_ev) @ self.W, axis=1)
