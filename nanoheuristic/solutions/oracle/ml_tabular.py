"""Oracle Heuristic: L1-Screened RankGauss + Hinge/Interaction Basis + RBF-Poly Ensemble for ml_tabular."""

from __future__ import annotations

import numpy as np

from nanoheuristic.primitives import closed_form_rbf_ridge_fit, closed_form_rbf_ridge_predict, rank_gauss_fit_transform


def _rich_basis(Z: np.ndarray, col_w: np.ndarray) -> np.ndarray:
    Zw = Z * col_w[None, :]
    top = np.argsort(-col_w)[:8]
    Zt = Z[:, top]
    pairs = [Zt[:, i] * Zt[:, j] for i in range(8) for j in range(i + 1, 8)]
    hinges = [(Zt > q).astype(np.float64) for q in (-0.5, 0.0, 0.25, 0.6)]
    return np.column_stack([np.ones(len(Z)), Zw, np.tanh(1.5 * Zt), np.abs(Zt), *pairs, *hinges])


class TabularModel:
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.X_ref = X_train.copy()
        Z = rank_gauss_fit_transform(X_train)
        assert isinstance(Z, np.ndarray)
        Y = np.eye(3, dtype=np.float64)[y_train]
        # Screen informative columns via max linear/abs/quadratic correlation with targets (suppresses OOD distractors 7..13!)
        d = Z.shape[1]
        rel = np.zeros(d, dtype=np.float64)
        Yc = Y - Y.mean(axis=0, keepdims=True)
        for j in range(d):
            c1 = np.abs(Z[:, j] @ Yc).max() / len(Z)
            c2 = np.abs((np.abs(Z[:, j]) - np.abs(Z[:, j]).mean()) @ Yc).max() / len(Z)
            c3 = max(np.abs(((Z[:, j] * Z[:, k]) @ Yc)).max() / len(Z) for k in range(d) if k != j)
            rel[j] = max(c1, c2, 0.85 * c3)
        self.col_w = np.clip((rel / (rel.max() + 1e-6)) ** 1.4, 0.08, 1.0)

        F = _rich_basis(Z, self.col_w)
        reg = 14.0 * np.eye(F.shape[1])
        reg[0, 0] = 1e-3
        self.W_poly = np.linalg.solve(F.T @ F + reg, F.T @ Y)
        self.rbf = closed_form_rbf_ridge_fit(Z * self.col_w[None, :], y_train, n_classes=3, reg=0.18, gamma=0.11)

    def predict(self, X: np.ndarray) -> np.ndarray:
        _, Z_ev = rank_gauss_fit_transform(self.X_ref, X)  # type: ignore[misc]
        logits_poly = _rich_basis(Z_ev, self.col_w) @ self.W_poly
        Xn_tr = self.rbf["Xn"]
        Xn = (Z_ev * self.col_w[None, :] - self.rbf["mu"]) / self.rbf["sd"]
        d2 = np.maximum(0.0, np.sum(Xn * Xn, axis=1, keepdims=True) + np.sum(Xn_tr * Xn_tr, axis=1) - 2.0 * (Xn @ Xn_tr.T))
        logits_rbf = np.exp(-float(self.rbf["gamma"]) * d2) @ self.rbf["alpha"]
        return np.argmax(0.58 * logits_poly + 0.42 * logits_rbf, axis=1)
