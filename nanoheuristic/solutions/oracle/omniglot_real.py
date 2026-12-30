"""Pure-Code Zero-NN Oracle for Real Omniglot 20-Way 1-Shot: Moment-Deskewed EDT Chamfer + Tangent Field."""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import affine_transform, distance_transform_edt

_YY, _XX = np.mgrid[0:28, 0:28].astype(np.float64)


def _norm_glyph(im: np.ndarray) -> np.ndarray:
    im64 = im.astype(np.float64)
    w = np.maximum(0.0, im64 - float(np.percentile(im64, 65)))
    s = float(w.sum())
    if s < 1e-4:
        return im64
    cx, cy = float((w * _XX).sum() / s), float((w * _YY).sum() / s)
    dx, dy = _XX - cx, _YY - cy
    vxx = float((w * dx * dx).sum() / s) + 0.5
    vyy = float((w * dy * dy).sum() / s) + 0.5
    vxy = float((w * dx * dy).sum() / s)
    sh = float(np.clip(vxy / vyy, -0.45, 0.45))
    sx = math.sqrt(max(vxx - sh * vxy, 1.5)) / 5.4
    sy = math.sqrt(max(vyy, 1.5)) / 5.4
    mat = np.array([[sy, 0.0], [sh * sx, sx]], dtype=np.float64)
    c0 = np.array([13.5, 13.5])
    out = affine_transform(im64, mat, offset=np.array([cy, cx]) - mat @ c0, order=1, mode="constant", cval=0.0)
    mx = float(out.max())
    return out / mx if mx > 1e-4 else out


def _repr_glyph(im: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bw = im > 0.34
    if bw.sum() < 5:
        bw = im >= np.percentile(im, 85)
    dt = distance_transform_edt(~bw)
    gy, gx = np.gradient(im)
    mag = np.hypot(gx, gy) + 1e-6
    ang = np.arctan2(gy, gx) % math.pi
    chans = []
    for b in range(4):
        c_ang = b * (math.pi / 4.0)
        diff = np.abs(((ang - c_ang + math.pi / 2.0) % math.pi) - math.pi / 2.0)
        wb = mag * np.maximum(0.0, 1.0 - diff / (math.pi / 3.2))
        chans.append(wb.reshape(7, 4, 7, 4).mean((1, 3)))
    hog = np.stack(chans, axis=0).ravel()
    hog /= np.linalg.norm(hog) + 1e-6
    return bw.astype(np.float64), dt, hog


class OneShotClassifier:
    def predict_episode(self, support: np.ndarray, queries: np.ndarray) -> np.ndarray:
        s_reps = [_repr_glyph(_norm_glyph(support[c])) for c in range(len(support))]
        c0 = np.array([13.5, 13.5])
        preds = []
        for q in queries:
            qn = _norm_glyph(q)
            best_c, best_cost = 0, 1e9
            for ang in (-0.30, -0.15, 0.0, 0.15, 0.30):
                if ang == 0.0:
                    qr = qn
                else:
                    ca, sa = math.cos(ang), math.sin(ang)
                    rm = np.array([[ca, -sa], [sa, ca]])
                    qr = affine_transform(qn, rm, offset=c0 - rm @ c0, order=1, mode="constant", cval=0.0)
                qbw, qdt, qhog = _repr_glyph(qr)
                qsum = float(qbw.sum()) + 1e-5
                for c, (sbw, sdt, shog) in enumerate(s_reps):
                    cham = float((qbw * sdt).sum() / qsum + (sbw * qdt).sum() / (float(sbw.sum()) + 1e-5))
                    cost = cham + 3.2 * (1.0 - float(np.dot(qhog, shog))) + 0.35 * abs(ang)
                    if cost < best_cost:
                        best_cost, best_c = cost, c
            preds.append(best_c)
        return np.asarray(preds, dtype=np.int64)
