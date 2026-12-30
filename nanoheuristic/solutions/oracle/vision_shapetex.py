import numpy as np

PARAMS = {
    "reg": 0.1,
    "gamma_s": 0.03,
    "gamma_t": 0.028,
    "w_add": 0.4725,
    "mask_thresh": 0.3,
    "bg_noise_k": 1.15
}

_YY, _XX = np.mgrid[0:24, 0:24].astype(np.float32)
_FY, _FX = np.mgrid[-12:12, -12:12].astype(np.float32)
_FR, _FA = np.hypot(_FY, _FX), np.arctan2(_FY, _FX)
_MID = (_FR >= 2.0) & (_FR <= 10.5)
_BANDS = [(_FR >= a) & (_FR < b) for a, b in ((1, 2.5), (2.5, 4.5), (4.5, 7), (7, 10), (10, 14))]
_E2F, _E4F = np.exp(2j * _FA[_MID]).astype(np.complex64), np.exp(4j * _FA[_MID]).astype(np.complex64)


def _morph3(m: np.ndarray, is_max: bool) -> np.ndarray:
    p = np.pad(m, ((0, 0), (1, 1), (1, 1)), mode="edge")
    op = np.maximum if is_max else np.minimum
    out = p[:, 1:-1, 1:-1].copy()
    for dy, dx in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        op(out, p[:, dy : dy + 24, dx : dx + 24], out=out)
    return out


def _pair_corr(fc: np.ndarray, m: np.ndarray, dy: int, dx: int) -> np.ndarray:
    sy1, sy2 = (slice(0, 24 - dy), slice(dy, 24)) if dy >= 0 else (slice(-dy, 24), slice(0, 24 + dy))
    sx1, sx2 = (slice(0, 24 - dx), slice(dx, 24)) if dx >= 0 else (slice(-dx, 24), slice(0, 24 + dx))
    v = m[:, sy1, sx1] * m[:, sy2, sx2]
    a, b = fc[:, sy1, sx1], fc[:, sy2, sx2]
    return ((a * b).sum(3) * v).sum((1, 2)) / (0.5 * (((a * a).sum(3) + (b * b).sum(3)) * v).sum((1, 2)) + 1e-6)


class Classifier:
    def _extract(self, X: np.ndarray):
        p = PARAMS
        imgs = X.astype(np.float32, copy=False)
        n = imgs.shape[0]
        bdr = np.concatenate([imgs[:, 0], imgs[:, -1], imgs[:, 1:-1, 0], imgs[:, 1:-1, -1]], axis=1)
        dmap = np.linalg.norm(imgs - np.median(bdr, axis=1)[:, None, None, :], axis=3)
        bdr_d = np.concatenate([dmap[:, 0], dmap[:, -1], dmap[:, 1:-1, 0], dmap[:, 1:-1, -1]], axis=1)
        dclean = np.maximum(np.float32(0.0), dmap - np.float32(p["bg_noise_k"]) * np.percentile(bdr_d, 90, axis=1).astype(np.float32)[:, None, None])
        dmax = np.percentile(dclean.reshape(n, -1), 97, axis=1).astype(np.float32)[:, None, None] + np.float32(1e-5)
        dnorm = np.clip(dclean / dmax, 0.0, 1.5)
        mask = _morph3(_morph3((dnorm > p["mask_thresh"]).astype(np.float32), True), False)
        small = mask.sum((1, 2)) < 12
        if np.any(small):
            mask[small] = (dnorm[small] > np.median(dnorm[small].reshape(-1, 576), 1)[:, None, None]).astype(np.float32)
        core = _morph3(mask, False)
        sc_m = core.sum((1, 2)) < 8
        core[sc_m] = mask[sc_m]

        # Rotation/shift/scale-invariant shape descriptors
        area = mask.sum((1, 2)) + 1e-5
        cy, cx = (mask * _YY).sum((1, 2)) / area, (mask * _XX).sum((1, 2)) / area
        dy, dx = _YY[None] - cy[:, None, None], _XX[None] - cx[:, None, None]
        rn = np.hypot(dy, dx) / (np.sqrt(area / np.float32(np.pi))[:, None, None] + 1e-4)
        ang = np.arctan2(dy, dx)
        m20, m02, m11 = (mask * dy * dy).sum((1, 2)) / area, (mask * dx * dx).sum((1, 2)) / area, (mask * dy * dx).sum((1, 2)) / area
        tr_c, diff_c = m20 + m02 + 1e-5, np.sqrt(np.maximum(0.0, (m20 - m02) ** 2 + 4.0 * m11 * m11))
        m_gx, m_gy = np.diff(mask, axis=2, prepend=mask[:, :, :1]), np.diff(mask, axis=1, prepend=mask[:, :1, :])
        mg = np.hypot(m_gx, m_gy)
        perim = mg.sum((1, 2)) + 1e-4
        bang = np.arctan2(m_gy, m_gx)
        w2, w4 = mask * (rn ** 2), mask * (rn ** 4)
        w2s, w4s = w2.sum((1, 2)) + 1e-5, w4.sum((1, 2)) + 1e-5
        rm = (mask * rn).sum((1, 2)) / area
        rs = np.sqrt(np.maximum(0.0, (mask * (rn - rm[:, None, None]) ** 2).sum((1, 2)) / area))
        sf = [area / 576.0, 4.0 * np.pi * area / (perim * perim), (tr_c + diff_c) / (tr_c - diff_c + 1e-4), tr_c / area, diff_c * diff_c / (area * area), rm, rs, (mask * rn).max((1, 2)), (mask * (rn > 1.15)).sum((1, 2)) / area, (mask * (rn > 1.30)).sum((1, 2)) / area]
        for k in (2, 3, 4, 5, 6, 8):
            ck, sk = np.cos(k * ang), np.sin(k * ang)
            cb, sb = np.cos(k * bang), np.sin(k * bang)
            sf += [np.hypot((w2 * ck).sum((1, 2)), (w2 * sk).sum((1, 2))) / w2s, np.hypot((w4 * ck).sum((1, 2)), (w4 * sk).sum((1, 2))) / w4s, np.hypot((mg * cb).sum((1, 2)), (mg * sb).sum((1, 2))) / perim]
        Fs = np.stack(sf, axis=1).astype(np.float64)

        # Rotation/color-invariant interior texture: Structure tensor + Hessian + Lag 1-2 RGB corr + FFT
        ca = core.sum((1, 2)) + 1e-5
        c3 = core[:, :, :, None]
        fc = imgs - ((imgs * c3).sum((1, 2)) / ca[:, None])[:, None, None, :]
        d1, d2 = dmax[:, 0, 0] + 1e-4, dmax[:, 0, 0] ** 2 + 1e-5
        fg_var = ((fc * fc) * c3).sum((1, 2, 3)) / (3.0 * ca)
        gx, gy = np.diff(fc, axis=2, append=fc[:, :, -1:, :]), np.diff(fc, axis=1, append=fc[:, -1:, :, :])
        gxx, gyy, gxy = (gx * gx * c3).sum((1, 2, 3)) / ca, (gy * gy * c3).sum((1, 2, 3)) / ca, (gx * gy * c3).sum((1, 2, 3)) / ca
        tr_g = gxx + gyy + 1e-6
        coh = np.sqrt(np.maximum(0.0, (gxx - gyy) ** 2 + 4.0 * gxy * gxy)) / tr_g
        gmag = np.sqrt((gx * gx + gy * gy).sum(3))
        gm_m = (gmag * core).sum((1, 2)) / ca
        gm_s = np.sqrt(np.maximum(0.0, ((gmag - gm_m[:, None, None]) ** 2 * core).sum((1, 2)) / ca))
        lum = fc.mean(3) / (np.sqrt(fg_var)[:, None, None] + 1e-3)
        lp = np.pad(lum, ((0, 0), (1, 1), (1, 1)), mode="edge")
        hxx, hyy = lp[:, 1:-1, :-2] + lp[:, 1:-1, 2:] - 2.0 * lum, lp[:, :-2, 1:-1] + lp[:, 2:, 1:-1] - 2.0 * lum
        hxy = 0.25 * (lp[:, 2:, 2:] - lp[:, 2:, :-2] - lp[:, :-2, 2:] + lp[:, :-2, :-2])
        hdet = hxx * hyy - hxy * hxy
        tf = [fg_var / d2, tr_g / d2, coh, gm_m / d1, gm_s / (gm_m + 1e-4), (np.abs(hxx + hyy) * core).sum((1, 2)) / ca, (np.maximum(hdet, 0.0) * core).sum((1, 2)) / ca, (np.maximum(-hdet, 0.0) * core).sum((1, 2)) / ca, (hdet * core).sum((1, 2)) / ca]
        for lag in (1, 2):
            c0, c90 = _pair_corr(fc, core, 0, lag), _pair_corr(fc, core, lag, 0)
            c45, c135 = _pair_corr(fc, core, lag, lag), _pair_corr(fc, core, lag, -lag)
            tf += [0.25 * (c0 + c90 + c45 + c135), np.hypot(c0 - c90, c45 - c135), np.abs(c0 + c90 - c45 - c135)]
        fft2 = np.fft.fftshift(np.fft.fft2(fc * c3, axes=(1, 2)), axes=(1, 2))
        spec = (fft2.real ** 2 + fft2.imag ** 2).sum(3).astype(np.float32)
        spec[:, 12, 12] = 0.0
        sn = spec / (spec.sum((1, 2), keepdims=True) + 1e-7)
        mid = sn[:, _MID]
        msum = mid.sum(1) + 1e-7
        tf += [np.abs(mid @ _E2F) / msum, np.abs(mid @ _E4F) / msum, mid.max(1) / (mid.mean(1) + 1e-7), -np.sum(np.where(sn > 1e-10, sn * np.log(np.maximum(sn, 1e-10)), 0.0), (1, 2))] + [sn[:, bm].sum(1) for bm in _BANDS]
        return Fs, np.stack(tf, axis=1).astype(np.float64)

    def _kernel(self, As, At, Bs, Bt):
        p = PARAMS
        d2s = np.maximum(0.0, np.sum(As * As, 1, keepdims=True) + np.sum(Bs * Bs, 1) - 2.0 * (As @ Bs.T))
        d2t = np.maximum(0.0, np.sum(At * At, 1, keepdims=True) + np.sum(Bt * Bt, 1) - 2.0 * (At @ Bt.T))
        Ks, Kt = np.exp(-p["gamma_s"] * d2s), np.exp(-p["gamma_t"] * d2t)
        return Ks * Kt + p["w_add"] * (Ks + Kt)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        Fs, Ft = self._extract(X_train)
        self.mu_s, self.sd_s = Fs.mean(0), Fs.std(0) + 1e-5
        self.mu_t, self.sd_t = Ft.mean(0), Ft.std(0) + 1e-5
        self.Xs, self.Xt = (Fs - self.mu_s) / self.sd_s, (Ft - self.mu_t) / self.sd_t
        self.classes = np.unique(y_train)
        Y = (y_train[:, None] == self.classes[None, :]).astype(np.float64)
        K = self._kernel(self.Xs, self.Xt, self.Xs, self.Xt)
        K[np.diag_indices_from(K)] += PARAMS["reg"]
        self.alpha = np.linalg.solve(K, Y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Fs, Ft = self._extract(X)
        K = self._kernel((Fs - self.mu_s) / self.sd_s, (Ft - self.mu_t) / self.sd_t, self.Xs, self.Xt)
        return self.classes[np.argmax(K @ self.alpha, axis=1)]
