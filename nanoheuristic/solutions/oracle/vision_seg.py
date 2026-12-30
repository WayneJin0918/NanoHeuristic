"""Oracle Heuristic: Retinex Illumination-Invariant Multi-Scale Patch Ridge + Bilateral CRF Smoothing for vision_seg."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

_Y, _X = (np.mgrid[0:24, 0:24].astype(np.float64) / 23.0)


def _extract_scene_features(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    feats, guides = [], []
    for im in X.astype(np.float64):
        # Local Retinex / white-balance illumination removal (eliminates diagonal cast shadows & twilight tint!)
        log_im = np.log(np.clip(im, 0.0, 1.0) + 0.07)
        wb = log_im - np.median(log_im, axis=(0, 1), keepdims=True)
        loc_illum = gaussian_filter(log_im, sigma=(3.5, 3.5, 0.0), mode="nearest")
        retinex = log_im - loc_illum

        lum = 0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]
        chrom = im / (im.sum(axis=-1, keepdims=True) + 0.12)
        gy, gx = np.gradient(lum)
        gmag = np.hypot(gx, gy)[..., None]
        # High-frequency brick/window & foliage dapple detector
        lap = np.abs(lum - uniform_filter(lum, size=3, mode="nearest"))[..., None]

        m3 = uniform_filter(wb, size=(3, 3, 1), mode="nearest")
        s3 = np.sqrt(np.maximum(0.0, uniform_filter(wb * wb, size=(3, 3, 1), mode="nearest") - m3 * m3))
        m7 = uniform_filter(wb, size=(7, 7, 1), mode="nearest")
        r3 = uniform_filter(retinex, size=(3, 3, 1), mode="nearest")
        s_ret = np.sqrt(np.maximum(0.0, uniform_filter(retinex * retinex, size=(5, 5, 1), mode="nearest") - r3 * r3))

        sp = np.stack([
            _Y, _X, _Y * _Y, np.abs(_X - 0.5), (_Y > 0.42).astype(np.float64), np.ones((24, 24)),
        ], axis=-1)
        f = np.concatenate([wb, chrom, retinex, m3, s3, m7, r3, s_ret, gmag, lap, sp], axis=-1)
        feats.append(f.reshape(-1, f.shape[-1]))
        guides.append(wb)
    return np.concatenate(feats, axis=0), np.stack(guides, axis=0)


def _bilateral_smooth_logits(logits: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """2-pass edge-preserving bilateral spatial label probability smoothing."""
    probs = logits.copy()
    for _ in range(2):
        acc = probs * 2.0
        w_sum = np.full((24, 24, 1), 2.0, dtype=np.float64)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            y0, y1 = max(0, -dy), 24 - max(0, dy)
            x0, x1 = max(0, -dx), 24 - max(0, dx)
            diff = guide[y0:y1, x0:x1] - guide[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            w = np.exp(-float(3.8) * np.sum(diff * diff, axis=-1, keepdims=True))
            acc[y0:y1, x0:x1] += w * probs[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            w_sum[y0:y1, x0:x1] += w
        probs = acc / w_sum
    return probs


class Segmenter:
    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> None:
        F, _ = _extract_scene_features(X_train)
        self.mu = F[:, :-1].mean(axis=0)
        self.sd = F[:, :-1].std(axis=0) + 1e-5
        Fn = np.column_stack([(F[:, :-1] - self.mu) / self.sd, np.ones(len(F))])
        y_flat = Y_train.ravel()
        # Inverse class-frequency weighting directly optimizes rare Vehicle/Foliage mIoU!
        cnts = np.bincount(y_flat, minlength=5).astype(np.float64) + 1.0
        cls_w = np.sqrt(cnts.mean() / cnts)
        sw = cls_w[y_flat]
        Fw = Fn * sw[:, None]
        Yw = np.eye(5, dtype=np.float64)[y_flat] * sw[:, None]
        reg = 35.0 * np.eye(Fn.shape[1])
        reg[-1, -1] = 1e-3
        self.W = np.linalg.solve(Fn.T @ Fw + reg, Fn.T @ Yw)

    def predict(self, X: np.ndarray) -> np.ndarray:
        F, guides = _extract_scene_features(X)
        Fn = np.column_stack([(F[:, :-1] - self.mu) / self.sd, np.ones(len(F))])
        raw_logits = (Fn @ self.W).reshape(len(X), 24, 24, 5)
        preds = np.empty((len(X), 24, 24), dtype=np.int64)
        for i in range(len(X)):
            preds[i] = np.argmax(_bilateral_smooth_logits(raw_logits[i], guides[i]), axis=-1)
        return preds
