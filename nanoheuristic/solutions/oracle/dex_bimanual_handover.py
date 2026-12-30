"""Oracle Heuristic for dex_bimanual_handover: L-inf lead intercept, flying handover & chamfer-admittance search."""

from __future__ import annotations

import math
import numpy as np

PARAMS = {
    "ho_x": 0.068,
    "ho_z": 0.056,
    "grasp_trig": 0.095,
    "lead_x": 0.032,
    "lead_z": 0.032,
    "ho_lead": 0.042,
    "z_transit": 0.048,
    "k_pos": 32.0,
    "k_chamfer": 2.6,
    "v_ch_min": 0.22,
    "k_in": 3.8,
    "vz_probe": -0.50,
    "vz_search": -0.32,
    "span_init": 0.075,
    "span_grow": 1.65,
}


class Policy:
    def __init__(self) -> None:
        self.reset({})

    def reset(self, info: dict) -> None:
        self.dt = float(info.get("dt", 0.025))
        self.x_anchor: float | None = None
        self.x_est: float | None = None
        self.found_hole = False
        self.in_search = False
        self.flat_cnt = 0
        self.s_dir = 1.0
        self.s_span = PARAMS["span_init"]
        self.last_ch: tuple[float, float] | None = None

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        lx, lz, _, rx, rz, _, ox, oz, ovx, ovz, hl, hr, hx, fx, fz, dep = (float(v) for v in obs)
        if self.x_anchor is None:
            self.x_anchor = hx
            self.x_est = hx

        # Phase 3: Right arm holds peg -> fast transit, chamfer admittance + expanding cow-path search, full plunge
        if hr > 0.5:
            vx_l = 0.0 if hl > 0.5 else float(np.clip(-15.0 * (lx + 0.30), -1.0, 1.0))
            vz_l, g_l = 0.0, -1.0
            x_tgt = self.x_est if self.x_est is not None else hx

            if dep > 0.012:
                self.found_hole, self.in_search, self.flat_cnt = True, False, 0
                self.x_est = rx
                vx_r = float(np.clip(p["k_in"] * fx, -0.85, 0.85))
                vz_r = -1.0 if abs(fx) < 0.45 else -0.65
            elif fz > 0.04 and abs(fx) > 0.012:
                self.in_search, self.flat_cnt = False, 0
                if self.last_ch is not None and fx * self.last_ch[1] < 0.0:
                    rx0, fx0 = self.last_ch
                    x_mid = (rx * abs(fx0) + rx0 * abs(fx)) / (abs(fx) + abs(fx0) + 1e-9)
                    self.x_est = x_mid
                    vx_r = float(np.clip(24.0 * (x_mid - rx), -0.68, 0.68))
                else:
                    raw = p["k_chamfer"] * fx
                    vx_r = float(np.clip(raw if abs(raw) >= p["v_ch_min"] else math.copysign(p["v_ch_min"], fx), -0.80, 0.80))
                    self.x_est = rx + math.copysign(0.010, fx)
                self.last_ch = (rx, fx)
                vz_r = -0.85 if abs(fx) < 0.25 else p["vz_probe"]
            elif fz > 0.04:
                # Flat surface outside chamfer (large OOD offset): expanding 1D cow-path search
                self.flat_cnt += 1
                if self.flat_cnt >= 2:
                    self.found_hole = False
                self.in_search = True
                self.last_ch = None
                x_goal = float(np.clip(self.x_anchor + self.s_dir * self.s_span, 0.12, 0.93))
                if abs(rx - x_goal) < 0.018:
                    self.s_dir *= -1.0
                    if self.s_dir > 0.0:
                        self.s_span = min(0.68, self.s_span * p["span_grow"] + 0.02)
                    x_goal = float(np.clip(self.x_anchor + self.s_dir * self.s_span, 0.12, 0.93))
                vx_r = float(np.clip(p["k_pos"] * (x_goal - rx), -1.0, 1.0))
                vz_r = p["vz_search"]
            elif self.in_search and not self.found_hole:
                x_goal = float(np.clip(self.x_anchor + self.s_dir * self.s_span, 0.12, 0.93))
                vx_r = float(np.clip(p["k_pos"] * (x_goal - rx), -1.0, 1.0))
                vz_r = p["vz_probe"]
            else:
                dx_h = x_tgt - rx
                vx_r = float(np.clip(p["k_pos"] * dx_h, -1.0, 1.0))
                vz_r = -1.0 if abs(dx_h) < 0.032 else float(np.clip(p["k_pos"] * (p["z_transit"] - rz), -1.0, 1.0))

            return np.array([vx_l, vz_l, g_l, vx_r, vz_r, 1.0], dtype=np.float64)

        # Phase 2: Left holds object -> sprint right & execute flying handover into Right's grasp envelope
        if hl > 0.5:
            ho_x, ho_z = p["ho_x"], p["ho_z"]
            close_r = math.hypot(rx - ox, rz - oz) < p["grasp_trig"]
            vx_l = float(np.clip(p["k_pos"] * (ho_x - lx), -1.0, 1.0))
            vz_l = float(np.clip(p["k_pos"] * (ho_z - lz), -1.0, 1.0))
            rx_tgt = float(np.clip(ox + p["ho_lead"], -0.06, ho_x)) if ox > -0.14 else ho_x
            rz_tgt = oz if ox > -0.14 else ho_z
            vx_r = float(np.clip(p["k_pos"] * (rx_tgt - rx), -1.0, 1.0))
            vz_r = float(np.clip(p["k_pos"] * (rz_tgt - rz), -1.0, 1.0))
            return np.array([vx_l, vz_l, 1.0, vx_r, vz_r, 1.0 if close_r else -1.0], dtype=np.float64)

        # Phase 1: Intercept moving object (Right catches directly if already in Right's reachable zone)
        if ox > 0.01 or (ox > -0.05 and (ovx > 0.35 or abs(rx - ox) < abs(lx - ox))):
            t_r = max(abs(ox - rx), abs(oz - rz)) / 0.95
            tx_r = float(np.clip(ox + ovx * t_r, -0.065, 0.94))
            tz_r = max(0.03, oz + ovz * t_r)
            cl_r = 1.0 if math.hypot(rx - ox, rz - oz) < p["grasp_trig"] else -1.0
            return np.array([0.0, 0.0, -1.0,
                             float(np.clip(p["k_pos"] * (tx_r - rx) + ovx / 0.95, -1.0, 1.0)),
                             float(np.clip(p["k_pos"] * (tz_r - rz), -1.0, 1.0)), cl_r], dtype=np.float64)

        # L-inf exact 2-step kinematic intercept for Left arm (independent vx, vz box limits)
        t_l = max(abs(ox - lx), max(0.0, abs(oz - lz) - p["lead_z"])) / 0.95
        t_l = max(abs(ox + ovx * t_l - lx), max(0.0, abs(oz + ovz * t_l - lz) - p["lead_z"])) / 0.95
        tx_l = float(np.clip(ox + ovx * t_l + (p["lead_x"] if ovx >= -0.05 else 0.0), -0.94, 0.068))
        tz_l = max(0.03, oz + ovz * t_l + p["lead_z"])
        cl_l = 1.0 if math.hypot(lx - ox, lz - oz) < p["grasp_trig"] else -1.0
        vx_l = float(np.clip(p["k_pos"] * (tx_l - lx) + ovx / 0.95, -1.0, 1.0))
        vz_l = float(np.clip(p["k_pos"] * (tz_l - lz), -1.0, 1.0))
        vx_r = float(np.clip(p["k_pos"] * (p["ho_x"] - rx), -1.0, 1.0))
        vz_r = float(np.clip(p["k_pos"] * (p["ho_z"] - rz), -1.0, 1.0))
        return np.array([vx_l, vz_l, cl_l, vx_r, vz_r, -1.0], dtype=np.float64)
