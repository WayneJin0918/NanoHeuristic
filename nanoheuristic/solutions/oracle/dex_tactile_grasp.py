"""Oracle Heuristic for dex_tactile_grasp: secant F_slip ID, lead-compensated slip-reflex & online k_lat adaptation."""

from __future__ import annotations

import math
import numpy as np

PARAMS = {
    "f_probe": 4.0,
    "margin": 1.15,
    "lead_gain": 1.55,
    "k_macro": 4.2,
    "c_macro": 0.70,
    "k_micro": 10.0,
    "c_micro": 0.25,
    "k_az": 1.10,
    "k_lat": 1.15,
    "k_p_slip": 9.5,
    "az_stiff": 2.4,
    "az_soft": 1.1,
    "vz_stiff": 0.95,
    "vz_soft": 0.72,
    "kp_z": 4.8,
    "deform_cap": 3.4,
}


class Policy:
    def __init__(self) -> None:
        self.reset({})

    def reset(self, info: dict) -> None:
        self.dt = float(info.get("dt", 0.02))
        self.f_max = float(info.get("f_max", 32.0))
        self.f_hold = PARAMS["f_probe"]
        self.f_floor = 1.4
        self.k_lat_est = PARAMS["k_lat"]
        self.s_ff = self.s_fd = 0.0
        self.c_est = 0.15
        self.prev_vs = self.vz_cmd_prev = 0.0
        self.contact_steps = self.stable_steps = 0
        self.prev_pt: tuple[float, float] | None = None

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        _, vz_hand, z_err, ap, contact, fn_norm, v_slip, deform, lat_acc, _ = (float(v) for v in obs)
        fn = max(0.0, fn_norm * self.f_max)

        # Phase 1: Close swiftly while open, drop to gentle probe force just before contact
        if contact < 0.5:
            f_tgt = p["f_probe"] if ap < 0.005 else min(12.0, p["f_probe"] + 5.0)
            self.vz_cmd_prev = 0.0
            return np.array([0.0, float(np.clip(2.0 * f_tgt / self.f_max - 1.0, -1.0, 1.0))], dtype=np.float64)

        self.contact_steps += 1
        # Online RLS compliance estimation: deform_cm = c_est * fn_N
        if fn > 1.0 and deform > 0.015:
            self.s_ff += fn * fn
            self.s_fd += fn * deform
            self.c_est = max(0.01, self.s_fd / max(self.s_ff, 1e-6))

        k_est = 1.0 / self.c_est
        f_cap = min(self.f_max - 0.3, p["deform_cap"] * k_est)
        load_now = math.hypot(1.0, self.k_lat_est * abs(lat_acc))
        max_jump = float(np.clip(1.6 + 0.42 * k_est, 2.0, 9.0))

        # Noise-immune slip reflex (>0.019 single-step OR 2-step confirmation) + 2-point secant F_slip estimator
        confirmed_micro = (v_slip > 0.0065 and self.prev_vs > 0.0065 and (v_slip + self.prev_vs) > 0.016)
        if v_slip > 0.019:
            self.stable_steps = 0
            self.f_floor = max(self.f_floor, fn / max(1.0, load_now))
            if abs(lat_acc) > 0.12 and self.contact_steps > 12:
                self.k_lat_est = min(6.0, self.k_lat_est + 0.35)
            f_est = fn + min(p["k_macro"] * v_slip + p["c_macro"], max_jump)
            if self.prev_pt is not None:
                fn0, vs0 = self.prev_pt
                if fn > fn0 + 0.8 and vs0 > v_slip + 0.025:
                    slope = (vs0 - v_slip) / (fn - fn0)
                    f_est = min(fn + v_slip / max(slope, 0.015), fn + 2.2 * max_jump)
            self.prev_pt = (fn, v_slip)
            self.f_hold = max(self.f_hold, f_est / max(1.0, load_now))
        elif confirmed_micro:
            self.stable_steps = 0
            self.prev_pt = None
            if abs(lat_acc) > 0.12 and self.contact_steps > 12:
                self.k_lat_est = min(6.0, self.k_lat_est + 0.30)
            else:
                self.f_floor = max(self.f_floor, fn / max(1.0, load_now))
                inc = min(p["k_micro"] * v_slip + p["c_micro"], 0.35 * max_jump)
                self.f_hold = max(self.f_hold + 0.25, fn / max(1.0, load_now) + inc)
        else:
            self.prev_pt = None
            self.stable_steps += 1
            if self.stable_steps > 10 and abs(lat_acc) < 0.08:
                self.f_hold = max(self.f_floor * 1.02, self.f_hold * 0.998)

        self.prev_vs = v_slip
        self.f_hold = float(np.clip(self.f_hold, 1.8, self.f_max - 0.5))

        # Phase 2: Smooth compliance-aware lift trajectory
        is_soft = (self.c_est > 0.22) or (deform > 1.7)
        az_lim = p["az_soft"] if is_soft else p["az_stiff"]
        vz_lim = (p["vz_soft"] if is_soft else p["vz_stiff"]) * 0.42

        if self.contact_steps < 3 or (self.stable_steps < 2 and vz_hand < 0.02):
            vz_des = 0.0
        elif v_slip > 0.019:
            vz_des = max(0.0, vz_hand - 2.5 * self.dt)
        else:
            vz_tgt = float(np.clip(p["kp_z"] * z_err, -vz_lim, vz_lim))
            dv_max = az_lim * self.dt
            vz_des = float(np.clip(vz_tgt, self.vz_cmd_prev - 2.0 * dv_max, self.vz_cmd_prev + dv_max))

        az_cmd = max(0.0, (vz_des - vz_hand) / self.dt)
        self.vz_cmd_prev = vz_des

        # Physics-invariant load feedforward + zero-overshoot discrete lead compensation for actuator lag
        load_mult = math.hypot(1.0 + p["k_az"] * (az_cmd / 9.81), self.k_lat_est * abs(lat_acc))
        slip_fb = p["k_p_slip"] * max(0.0, v_slip - 0.012)
        f_des = self.f_hold * p["margin"] * load_mult + slip_fb
        if v_slip <= 0.019:
            f_des = min(f_des, f_cap)
        f_cmd = fn + p["lead_gain"] * (f_des - fn) if f_des > fn else f_des
        if v_slip <= 0.04:
            f_cmd = min(f_cmd, 1.32 * f_des)
        f_cmd = float(np.clip(f_cmd, 1.5, min(self.f_max - 0.1, f_cap if v_slip <= 0.019 else self.f_max - 0.1)))

        a_lift = float(np.clip(vz_des / 0.42, -1.0, 1.0))
        a_grip = float(np.clip(2.0 * f_cmd / self.f_max - 1.0, -1.0, 1.0))
        return np.array([a_lift, a_grip], dtype=np.float64)
