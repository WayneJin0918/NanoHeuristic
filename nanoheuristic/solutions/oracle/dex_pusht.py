"""Oracle Heuristic for dex_pusht: friction-adapted coasting MPC over 4-disk contact bank with precision centering."""

import math
import numpy as np

PARAMS = {
    "w_th_pos": 0.078, "w_th_mid": 0.085, "w_th_big": 0.22, "coast_scale": 0.96,
    "t_switch": 0.13, "t_reg": 0.07, "r_stage": 0.145, "r_orb": 0.305,
    "k_push": 0.756, "k_drive": 15.0, "k_lat": 28.0, "k_move": 18.4,
}

_DISKS = np.array([[0.0, -0.14], [0.0, 0.0], [-0.12, 0.11], [0.12, 0.11]], dtype=np.float64)


def _build_bank() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d_i, n_l, p_c, rxn = [], [], [], []
    for i in range(4):
        di, oth = _DISKS[i], np.delete(_DISKS, i, axis=0)
        for phi in np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False):
            n = np.array([math.cos(phi), math.sin(phi)])
            pc, pa = di - 0.112 * n, di - 0.148 * n
            if np.min(np.linalg.norm(oth - pc, axis=1)) >= 0.115 and np.min(np.linalg.norm(oth - pa, axis=1)) >= 0.118:
                d_i.append(i); n_l.append(n); p_c.append(pc); rxn.append(float(di[0] * n[1] - di[1] * n[0]))
    return np.array(d_i, np.int32), np.array(n_l), np.array(p_c), np.array(rxn)


_C_DISK, _C_NLOC, _C_PCLOC, _C_RXN = _build_bank()


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _seg_clear(a: np.ndarray, b: np.ndarray, wd: np.ndarray, rad: float) -> bool:
    s = b - a
    t = np.clip(((wd - a) @ s) / (float(s @ s) + 1e-9), 0.0, 1.0)
    return float(np.min(np.linalg.norm(wd - (a + t[:, None] * s[None, :]), axis=1))) >= rad


class Policy:
    def __init__(self) -> None:
        self.reset({})

    def reset(self, info: dict) -> None:
        self.dt = float(info.get("dt", 0.025))
        self.alpha, self.gamma = 28.0, 0.883
        self.prev_b: tuple[float, float, float] | None = None
        self.prev_v = (0.0, 0.0, 0.0)
        self.cur_idx, self.in_push, self.spin_sign = -1, False, 1.0

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        px, py, pvx, pvy, bx, by, cb, sb, gx, gy, cg, sg = (float(v) for v in obs)
        bth, gth = math.atan2(sb, cb), math.atan2(sg, cg)
        pos_p, pos_b, R_T = np.array([px, py]), np.array([bx, by]), np.array([[cb, sb], [-sb, cb]])
        wd = pos_b + _DISKS @ R_T
        d_all = np.linalg.norm(wd - pos_p, axis=1)
        im = int(np.argmin(d_all))

        if self.prev_b is not None:
            bvx, bvy, bw = (bx - self.prev_b[0]) / self.dt, (by - self.prev_b[1]) / self.dt, _wrap(bth - self.prev_b[2]) / self.dt
            vp_n, v_n = math.hypot(self.prev_v[0], self.prev_v[1]), math.hypot(bvx, bvy)
            if d_all[im] > 0.125 and vp_n > 0.05 and 0.50 < v_n / vp_n < 0.97:
                self.gamma = 0.85 * self.gamma + 0.15 * (v_n / vp_n)
            dvn, dw = math.hypot(bvx - self.gamma * self.prev_v[0], bvy - self.gamma * self.prev_v[1]), bw - self.gamma * self.prev_v[2]
            if dvn > 0.025 and d_all[im] < 0.125:
                n_a, r_a = (wd[im] - pos_p) / (d_all[im] + 1e-9), wd[im] - pos_b
                rxn_a = float(r_a[0] * n_a[1] - r_a[1] * n_a[0])
                if abs(rxn_a) > 0.045 and 6.0 <= dw / (dvn * rxn_a) <= 70.0:
                    self.alpha = 0.85 * self.alpha + 0.15 * (dw / (dvn * rxn_a))
            self.prev_v = (bvx, bvy, bw)
        else:
            bvx = bvy = bw = 0.0
        self.prev_b = (bx, by, bth)

        tau = p["coast_scale"] * (self.gamma / max(0.04, 1.0 - self.gamma)) * self.dt
        ex, ey, eth = gx - (bx + tau * bvx), gy - (by + tau * bvy), _wrap(gth - (bth + tau * bw))
        if abs(eth) > 2.4:
            eth = math.copysign(abs(eth), self.spin_sign)
        elif abs(eth) > 0.15:
            self.spin_sign = 1.0 if eth >= 0.0 else -1.0

        pe_s, pe_r, ae_r = math.hypot(ex, ey), math.hypot(gx - bx, gy - by), abs(_wrap(gth - bth))
        if pe_s < 0.008 and abs(eth) < 0.032:
            self.in_push = False
            return np.clip(0.55 * (pos_p - wd[im]) / (d_all[im] + 1e-6), -1.0, 1.0) if d_all[im] < 0.122 else np.zeros(2)

        nw, pcw, weff = _C_NLOC @ R_T, pos_b + _C_PCLOC @ R_T, self.alpha * _C_RXN
        w_th = p["w_th_big"] if abs(eth) > 0.40 else (p["w_th_pos"] if (abs(eth) < 0.12 and pe_s > 0.030) else p["w_th_mid"])
        num = np.maximum(0.0, ex * nw[:, 0] + ey * nw[:, 1] + w_th * eth * weff)
        den = 1.0 + w_th * weff * weff
        ds_opt = np.minimum(num / den, 0.30)
        dv_red = 2.0 * num * ds_opt - den * ds_opt * ds_opt

        rel_p, rel_c = pos_p - pos_b, pcw - pos_b
        r_now = math.hypot(float(rel_p[0]), float(rel_p[1])) + 1e-6
        cos_a = (rel_c[:, 0] * rel_p[0] + rel_c[:, 1] * rel_p[1]) / (r_now * (np.linalg.norm(rel_c, axis=1) + 1e-6))
        d_trav = np.linalg.norm(pcw - pos_p, axis=1) + np.where(cos_a < 0.25, 0.30 * (0.25 - cos_a), 0.0)
        t_sw = np.zeros_like(d_trav)
        if self.cur_idx >= 0:
            ci = int(_C_DISK[self.cur_idx])
            n_ref = (wd[ci] - pos_p) / (d_all[ci] + 1e-9) if self.in_push else nw[self.cur_idx]
            in_cone = (_C_DISK == ci) & ((nw @ n_ref) > (0.88 if self.in_push else 0.85))
            t_sw = np.where(in_cone, 0.0, p["t_switch"] if self.in_push else 0.35 * p["t_switch"])
        best = int(np.argmax(dv_red / (d_trav / 0.85 + ds_opt / 0.65 + t_sw + p["t_reg"])))
        self.cur_idx = best

        bi = int(_C_DISK[best])
        di, n, ds_b = wd[bi], nw[best], float(ds_opt[best])
        t_vec, p_stage, rel = np.array([-n[1], n[0]]), di - p["r_stage"] * n, pos_p - di
        s_along, s_lat_s, d_other = -float(rel @ n), float(rel @ t_vec), float(np.min(np.delete(d_all, bi)))

        if s_along > 0.060 and abs(s_lat_s) < (0.045 if self.in_push else 0.022) and math.hypot(px - pcw[best, 0], py - pcw[best, 1]) < 0.115 and d_other >= 0.108:
            self.in_push = True
            fine = pe_r < 0.032 and ae_r < 0.12
            pen = float(np.clip((0.35 if fine else p["k_push"]) * ds_b, 0.004 if fine else 0.008, 0.035 if fine else 0.074))
            vmax = float(np.clip((0.12 + 6.0 * ds_b) if fine else (0.22 + 9.0 * ds_b), 0.12, 0.60 if fine else 1.0))
            v = (p["k_drive"] * (s_along - (0.110 - pen))) * n - (p["k_lat"] * s_lat_s) * t_vec + np.array([bvx, bvy]) / 0.85
            vn = float(np.linalg.norm(v))
            return v * (vmax / vn) if vn > vmax else v

        self.in_push = False
        if d_all[im] < 0.122:
            return np.clip((pos_p - wd[im]) / (d_all[im] + 1e-6), -1.0, 1.0)
        p_chk = pos_p + 0.015 * np.array([pvx, pvy])
        if _seg_clear(pos_p, p_stage, wd, 0.120) and _seg_clear(p_chk, p_stage, wd, 0.118):
            return np.clip(p["k_move"] * (p_stage - pos_p), -1.0, 1.0)
        if r_now < p["r_orb"] - 0.018:
            return np.clip(rel_p / r_now, -1.0, 1.0)
        ang_p, ang_s = math.atan2(py - by, px - bx), math.atan2(float(p_stage[1]) - by, float(p_stage[0]) - bx)
        d_ang = _wrap(ang_s - ang_p)
        if abs(bx + p["r_orb"] * math.cos(ang_p + 0.5 * d_ang)) > 0.88 or abs(by + p["r_orb"] * math.sin(ang_p + 0.5 * d_ang)) > 0.88:
            d_ang -= math.copysign(2.0 * math.pi, d_ang)
        an = ang_p + float(np.clip(d_ang, -0.35, 0.35))
        return np.clip(p["k_move"] * (pos_b + p["r_orb"] * np.array([math.cos(an), math.sin(an)]) - pos_p), -1.0, 1.0)
