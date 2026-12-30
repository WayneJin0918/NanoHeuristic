import math

import numpy as np

PARAMS = {
    "p_fast": 9.45,
    "p_slow": 3.24,
    "k_i": 3.5,
    "u_tr_frac": 0.567,
    "k_e": 2.6,
    "e_tgt": 0.05,
    "k_s": 4.2,
    "k_xc": 0.43605,
    "k_vc": 0.297,
    "catch_cos": 0.8,
    "x_bar": 1.62,
}


class Policy:
    def __init__(self):
        self.reset({})

    def reset(self, info: dict):
        self.int_x = 0.0
        self.prev = None
        self.prev_u = 0.0
        self.prev_tvx = 0.0
        # Online 2x2 RLS: theta_ddot = w2*sin(th) + c_ax*(cos(th)*x_ddot)
        self.a00, self.a01, self.a11 = 0.05, 0.0, 0.02
        self.b0, self.b1 = 0.05 * 18.0, 0.0
        self.suu, self.sux = 0.05, 0.50
        self.w2, self.c_ax, self.c_u = 18.0, -1.5, 10.0

    def _update_id(self, xd: float, cth: float, sth: float, thd: float):
        if self.prev is None:
            return
        pxd, pcth, psth, pthd = self.prev
        ax, ath = (xd - pxd) * 50.0, (thd - pthd) * 50.0
        f0, f1 = 0.5 * (sth + psth), 0.5 * (cth + pcth) * ax
        self.a00 += f0 * f0
        self.a01 += f0 * f1
        self.a11 += f1 * f1
        self.b0 += f0 * ath
        self.b1 += f1 * ath
        det = self.a00 * self.a11 - self.a01 * self.a01
        if det > 1e-4:
            w2 = (self.a11 * self.b0 - self.a01 * self.b1) / det
            cax = (self.a00 * self.b1 - self.a01 * self.b0) / det
            if 2.0 <= w2 <= 80.0:
                self.w2 = w2
            if 0.15 <= abs(cax) <= 10.0:
                self.c_ax = cax
        if abs(self.prev_u) > 0.15:
            self.suu += self.prev_u * self.prev_u
            self.sux += self.prev_u * ax
            cu = self.sux / self.suu
            if 1.0 <= abs(cu) <= 60.0:
                self.c_u = cu

    def act(self, obs: np.ndarray, step: int) -> float:
        x, xd, cth, sth, thd, tx, tvx = (float(v) for v in obs)
        p = PARAMS
        self._update_id(xd, cth, sth, thd)
        tv_acc = max(-4.0, min(4.0, (tvx - self.prev_tvx) * 50.0)) if self.prev is not None else 0.0
        self.prev, self.prev_tvx = (xd, cth, sth, thd), tvx

        if step == 0 and cth < 0.7:
            u = -1.0 if x > 0.05 else 1.0
            self.prev_u = u
            return u

        w2, invL, cu = self.w2, abs(self.c_ax), self.c_u
        s = 1.0 if self.c_ax >= 0.0 else -1.0
        su = 1.0 if cu >= 0.0 else -1.0
        th = math.atan2(sth, cth)
        e_norm = 0.5 * thd * thd / w2 + (cth - 1.0)
        x_pred = x + 0.28 * xd

        # Emergency OOB safeguard
        if abs(x + 0.20 * xd) > 2.05:
            u = -su * math.copysign(1.0, x + 0.20 * xd)
        elif cth > p["catch_cos"] and (e_norm < 0.95 or cth > 0.90):
            # Exact 4-pole Ackermann placement scaled by natural frequency sqrt(w2/15)
            ws = math.sqrt(w2 / 15.0)
            pf, ps = p["p_fast"] * ws, p["p_slow"] * ws
            c3 = 2.0 * (pf + ps)
            c2 = pf * pf + 4.0 * pf * ps + ps * ps
            c1 = 2.0 * pf * ps * (pf + ps)
            c0 = (pf * ps) ** 2
            kx, kv = c0 / w2, c1 / w2
            k1, k2 = w2 + c2 + kx, c3 + kv
            tx_safe = max(-1.75, min(1.75, tx))
            ex, ev = x - tx_safe, xd - tvx
            self.int_x = max(-1.2, min(1.2, self.int_x + ex * 0.02))
            u_lim = p["u_tr_frac"] * (k1 / invL)
            a_track = max(-u_lim, min(u_lim, kx * ex + kv * ev + p["k_i"] * self.int_x - tv_acc))
            ax_des = (-s / invL) * (k1 * th + k2 * thd) + a_track
            u = ax_des / cu
        else:
            # Physics-adapted Astrom-Furuta energy-shaping swing-up
            self.int_x *= 0.85
            e_err = e_norm - p["e_tgt"]
            if abs(thd) < 0.35 and cth < -0.55:
                u_pump = -1.0 if x > 0.05 else 1.0
            else:
                u_pump = max(-1.0, min(1.0, -s * su * p["k_e"] * e_err * math.tanh(p["k_s"] * thd * cth)))
            tx_c = max(-1.0, min(1.0, tx))
            u = u_pump - su * (p["k_xc"] * (x - 0.55 * tx_c) + p["k_vc"] * xd)
            if abs(x_pred) > p["x_bar"]:
                u = su * (-3.2 * (x_pred - math.copysign(p["x_bar"], x_pred)) - 0.55 * xd)

        u = float(max(-1.0, min(1.0, u)))
        self.prev_u = u
        return u
