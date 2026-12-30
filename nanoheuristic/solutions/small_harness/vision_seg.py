"""Small-Model Harness (~30 SLOC, white-balance norm + patch context Ridge + AutoTuner) for vision_seg."""

import numpy as np
from scipy.ndimage import uniform_filter

PARAMS = {
    "reg": 7.800000000000001,
    "smooth": 1.0
}
_YY, _XX = (np.mgrid[0:24, 0:24].astype(np.float64) / 23.0)


def _pix_feats(X: np.ndarray) -> np.ndarray:
    med = np.median(X, axis=(1, 2), keepdims=True) + 0.08
    Xn = X / med
    out = []
    for im in Xn:
        m3 = uniform_filter(im, size=(3, 3, 1), mode="nearest")
        s3 = np.sqrt(np.maximum(0.0, uniform_filter(im * im, size=(3, 3, 1), mode="nearest") - m3 * m3))
        f = np.concatenate([im, m3, s3, _YY[..., None], _XX[..., None], np.ones((24, 24, 1))], axis=-1)
        out.append(f.reshape(-1, f.shape[-1]))
    return np.concatenate(out, axis=0)


class Segmenter:
    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> None:
        F = _pix_feats(X_train)
        Y = np.eye(5, dtype=np.float64)[Y_train.ravel()]
        self.W = np.linalg.solve(F.T @ F + PARAMS["reg"] * np.eye(F.shape[1]), F.T @ Y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = (_pix_feats(X) @ self.W).reshape(len(X), 24, 24, 5)
        if PARAMS["smooth"] > 0.5:
            logits = uniform_filter(logits, size=(1, 3, 3, 1), mode="nearest")
        return np.argmax(logits, axis=-1)
