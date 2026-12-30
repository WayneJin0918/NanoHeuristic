"""Pure-Code Zero-NN Oracle for Real Fashion-MNIST: Illumination-Plane Removal + Multi-View Pinverse Patches + LOO Co-Occurrence."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

_ZERO = np.float32(0.0)


def _avg_pool2(x: np.ndarray) -> np.ndarray:
    p = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    return np.float32(0.25) * (p[:, :-2:2, :-2:2] + p[:, 1:-1:2, :-2:2] + p[:, :-2:2, 1:-1:2] + p[:, 1:-1:2, 1:-1:2])


def _clean_fmnist(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Fm = median_filter(X, size=(1, 3, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:28, 0:28].astype(np.float32)
    B = np.stack([np.ones_like(xx), (xx - 13.5) / 14.0, (yy - 13.5) / 14.0], axis=-1).reshape(-1, 3)
    bm = np.zeros((28, 28), dtype=bool)
    bm[:2, :] = bm[-2:, :] = bm[:, :2] = bm[:, -2:] = True
    coeff = Fm.reshape(len(Fm), -1)[:, bm.ravel()] @ np.linalg.pinv(B[bm.ravel()]).T.astype(np.float32)
    Fc = np.clip(Fm - (coeff @ B.T).reshape(len(Fm), 28, 28), _ZERO, np.float32(1.2))[..., None]
    Fc = (Fc - Fc.mean((1, 2), keepdims=True)) / (Fc.std((1, 2), keepdims=True) + np.float32(0.06))
    gx, gy = np.zeros_like(Fc), np.zeros_like(Fc)
    gx[:, :, 1:-1] = Fc[:, :, 2:] - Fc[:, :, :-2]
    gy[:, 1:-1, :] = Fc[:, 2:, :] - Fc[:, :-2, :]
    return Fc, np.concatenate([Fc, gx, gy], axis=3)


class Classifier:
    def _fit_view(self, V: np.ndarray, Y: np.ndarray, n_filt: int = 384) -> dict:
        p = V[:, 12:16, 12:16, :].reshape(len(V), -1)[:n_filt]
        G = (p @ p.T) + np.float32(0.015 * len(p)) * np.eye(len(p), dtype=np.float32)
        W = (p.T @ np.linalg.inv(G)).astype(np.float32)
        F_tr = self._fwd_view(V, W)
        mu = F_tr.mean(0, keepdims=True)
        Fn = (F_tr - mu) / (np.linalg.norm(F_tr - mu, axis=1, keepdims=True) + np.float32(1e-6))
        K = (Fn @ Fn.T).astype(np.float32)
        K = K * ((np.float32(1.0) + K) ** 2)
        K[np.arange(len(Fn)), np.arange(len(Fn))] += np.float32(0.08)
        invK = np.linalg.inv(K).astype(np.float32)
        alpha = invK @ Y
        s_loo = Y - alpha / (np.diag(invK)[:, None] + np.float32(1e-7))
        s_loo /= np.linalg.norm(s_loo, axis=1, keepdims=True) + np.float32(1e-6)
        return {"W": W, "mu": mu, "Fn": Fn, "alpha": alpha, "s_loo": s_loo}

    def _fwd_view(self, V: np.ndarray, W: np.ndarray) -> np.ndarray:
        def half(arr: np.ndarray) -> np.ndarray:
            outs = []
            for i in range(0, len(arr), 500):
                sub = arr[i : i + 500]
                win = np.lib.stride_tricks.sliding_window_view(sub, (4, 4), axis=(1, 2))[:, ::2, ::2]
                gh, gw = win.shape[1], win.shape[2]
                act = (win.reshape(len(sub), gh * gw, -1) @ W).reshape(len(sub), gh, gw, -1)
                act /= np.linalg.norm(act, axis=-1, keepdims=True) + np.float32(1e-5)
                act = np.maximum(_ZERO, act - np.float32(0.035))
                act = _avg_pool2(act * act * act)
                f = np.power(act.reshape(len(sub), -1) + np.float32(1e-8), np.float32(0.3))
                f /= np.linalg.norm(f, axis=1, keepdims=True) + np.float32(1e-6)
                outs.append(f)
            return np.concatenate(outs, axis=0)

        return np.float32(0.5) * (half(V) + half(V[:, :, ::-1, :]))

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        v1, v2 = _clean_fmnist(X_train)
        Y = np.eye(10, dtype=np.float32)[y_train] - np.float32(0.1)
        self.m1 = self._fit_view(v1, Y, 384)
        self.m2 = self._fit_view(v2, Y, 384)
        s_sum = self.m1["s_loo"] + self.m2["s_loo"]
        s_sum /= np.linalg.norm(s_sum, axis=1, keepdims=True) + np.float32(1e-6)
        self.s_tr = s_sum
        Ks = (s_sum @ s_sum.T).astype(np.float32)
        Ks = Ks * ((np.float32(1.0) + Ks) ** 5)
        self.alpha_meta = np.linalg.solve(Ks + np.float32(0.25) * np.eye(len(s_sum), dtype=np.float32), Y)

    def _pred_view(self, V: np.ndarray, m: dict) -> np.ndarray:
        F = self._fwd_view(V, m["W"]) - m["mu"]
        F /= np.linalg.norm(F, axis=1, keepdims=True) + np.float32(1e-6)
        K = (F @ m["Fn"].T).astype(np.float32)
        s = (K * ((np.float32(1.0) + K) ** 2)) @ m["alpha"]
        return s / (np.linalg.norm(s, axis=1, keepdims=True) + np.float32(1e-6))

    def predict(self, X: np.ndarray) -> np.ndarray:
        v1, v2 = _clean_fmnist(X)
        s = self._pred_view(v1, self.m1) + self._pred_view(v2, self.m2)
        s /= np.linalg.norm(s, axis=1, keepdims=True) + np.float32(1e-6)
        Ks = (s @ self.s_tr.T).astype(np.float32)
        return ((Ks * ((np.float32(1.0) + Ks) ** 5)) @ self.alpha_meta).argmax(1)
