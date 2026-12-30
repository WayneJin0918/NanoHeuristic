"""Pure-Code Zero-NN Oracle for Real CIFAR-10: Coates-ZCA 6x6 Whitened Patch Pyramid + Spatial HOG + LOO Co-Occurrence."""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import median_filter


def _prep_cifar(X: np.ndarray) -> np.ndarray:
    Xm = median_filter(X, size=(1, 3, 3, 1)).astype(np.float32)
    g_mu = Xm.mean((1, 2, 3), keepdims=True)
    g_sd = Xm.std((1, 2, 3), keepdims=True) + np.float32(0.05)
    return (Xm - g_mu) / g_sd


class Classifier:
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        Cn = _prep_cifar(X_train)
        n_tr = len(Cn)
        rng = np.random.default_rng(2026)
        win = np.lib.stride_tricks.sliding_window_view(Cn, (6, 6), axis=(1, 2))[:, ::3, ::3].reshape(-1, 108)
        sub = win[rng.choice(len(win), size=min(12000, len(win)), replace=False)].copy()
        sub = (sub - sub.mean(1, keepdims=True)) / np.sqrt(sub.var(1, keepdims=True) + np.float32(0.08))
        self.mu_p = sub.mean(0, keepdims=True)
        sc = sub - self.mu_p
        ev, U = np.linalg.eigh((sc.T @ sc) / np.float32(len(sc)) + np.float32(0.01) * np.eye(108, dtype=np.float32))
        zca = (U * (np.float32(1.0) / np.sqrt(np.maximum(ev, np.float32(1e-5))))) @ U.T
        D = (sc[:768] @ zca).astype(np.float32)
        D /= np.linalg.norm(D, axis=1, keepdims=True) + np.float32(1e-6)
        self.W_zca = (zca @ D.T).astype(np.float32)

        F_tr = self._feats(Cn)
        self.mu_f = F_tr.mean(0, keepdims=True)
        F_tr = (F_tr - self.mu_f) / (np.linalg.norm(F_tr - self.mu_f, axis=1, keepdims=True) + np.float32(1e-6))
        self.F_tr = F_tr

        Y = np.eye(10, dtype=np.float32)[y_train] - np.float32(0.1)
        self.Y = Y
        K = (F_tr @ F_tr.T).astype(np.float32)
        K = K * ((np.float32(1.0) + K) ** 3)
        K[np.arange(n_tr), np.arange(n_tr)] += np.float32(0.20)
        invK = np.linalg.inv(K).astype(np.float32)
        self.alpha1 = invK @ Y

        # Jiayi Weng's Stage-2 Leave-One-Out Class Co-Occurrence Second-Look Reranker!
        s_loo = Y - self.alpha1 / (np.diag(invK)[:, None] + np.float32(1e-7))
        s_loo /= np.linalg.norm(s_loo, axis=1, keepdims=True) + np.float32(1e-6)
        self.s_loo = s_loo
        Ks = (s_loo @ s_loo.T).astype(np.float32)
        Ks = Ks * ((np.float32(1.0) + Ks) ** 4)
        self.alpha2 = np.linalg.solve(Ks + np.float32(0.45) * np.eye(n_tr, dtype=np.float32), Y)

    def _zca_pool(self, arr: np.ndarray) -> np.ndarray:
        chunks = []
        for i in range(0, len(arr), 500):
            w = np.lib.stride_tricks.sliding_window_view(arr[i : i + 500], (6, 6), axis=(1, 2))[:, ::2, ::2]
            fl = w.reshape(len(w), 14, 14, 108).astype(np.float32)
            fl = (fl - fl.mean(-1, keepdims=True)) / np.sqrt(fl.var(-1, keepdims=True) + np.float32(0.08))
            z = (fl - self.mu_p) @ self.W_zca
            pos = np.maximum(np.float32(0.0), z - z.mean(-1, keepdims=True))
            neg = np.maximum(np.float32(0.0), -z - (-z).mean(-1, keepdims=True))
            act = np.concatenate([pos, neg], axis=-1)
            q = np.concatenate([
                act[:, :7, :7].mean((1, 2)), act[:, :7, 7:].mean((1, 2)),
                act[:, 7:, :7].mean((1, 2)), act[:, 7:, 7:].mean((1, 2)), act[:, 3:11, 3:11].mean((1, 2)),
            ], axis=1)
            q = np.power(q + np.float32(1e-8), np.float32(0.45))
            q /= np.linalg.norm(q, axis=1, keepdims=True) + np.float32(1e-6)
            chunks.append(q)
        return np.concatenate(chunks, axis=0)

    def _feats(self, Cn: np.ndarray) -> np.ndarray:
        f_zca = np.float32(0.5) * (self._zca_pool(Cn) + self._zca_pool(Cn[:, :, ::-1, :]))
        gray = Cn.mean(3)
        gx, gy = np.zeros_like(gray), np.zeros_like(gray)
        gx[:, :, 1:-1] = gray[:, :, 2:] - gray[:, :, :-2]
        gy[:, 1:-1, :] = gray[:, 2:, :] - gray[:, :-2, :]
        mag = np.hypot(gx, gy)
        ang = np.arctan2(gy, gx) % np.float32(math.pi)
        hog = [mag * np.maximum(np.float32(0.0), np.float32(1.0) - np.abs(((ang - b * math.pi / 6 + math.pi / 2) % math.pi) - math.pi / 2) / (math.pi / 5)) for b in range(6)]
        hog_a = np.stack(hog, axis=-1).reshape(len(Cn), 8, 4, 8, 4, 6).mean((2, 4)).reshape(len(Cn), -1)
        hog_a /= np.linalg.norm(hog_a, axis=1, keepdims=True) + np.float32(1e-6)
        col_g = Cn.reshape(len(Cn), 4, 8, 4, 8, 3).mean((2, 4)).reshape(len(Cn), -1)
        col_g /= np.linalg.norm(col_g, axis=1, keepdims=True) + np.float32(1e-6)
        return np.concatenate([f_zca, np.float32(0.65) * hog_a, np.float32(0.32) * col_g], axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        Cn = _prep_cifar(X)
        F = self._feats(Cn) - self.mu_f
        F /= np.linalg.norm(F, axis=1, keepdims=True) + np.float32(1e-6)
        K = (F @ self.F_tr.T).astype(np.float32)
        K = K * ((np.float32(1.0) + K) ** 3)
        s1 = K @ self.alpha1
        s1 /= np.linalg.norm(s1, axis=1, keepdims=True) + np.float32(1e-6)
        Ks = (s1 @ self.s_loo.T).astype(np.float32)
        Ks = Ks * ((np.float32(1.0) + Ks) ** 4)
        return (np.float32(0.65) * s1 + np.float32(0.35) * (Ks @ self.alpha2)).argmax(1)
