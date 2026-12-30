"""Oracle Heuristic for dex_inhand_rotate: zero-idle optimal 3-finger gait, EMA slip-reflex & CoM integral hold."""

from __future__ import annotations

import numpy as np

PARAMS = {
    "q_reset": 0.27,
    "q_stagger": 0.16,
    "pace_gain": 1.45,
    "fn_ready": 0.40,
    "f_base": 0.65,
    "k_vz": 22.0,
    "k_z": 16.0,
    "k_sr": 4.0,
    "v_gait_max": 0.94,
    "kp_sprint": 3.0,
    "kd_sprint": 0.14,
    "kp_hold": 3.0,
    "ki_hold": 6.5,
    "kd_hold": 0.22,
}


class Policy:
    def __init__(self) -> None:
        self.reset({})

    def reset(self, info: dict) -> None:
        self.dt = float(info.get("dt", 0.02))
        self.q_lim = float(info.get("q_limit", 0.45))
        self.reset_idx: int | None = None
        self.settle = 0
        self.f_adapt = PARAMS["f_base"]
        self.int_err = 0.0
        self.prev_dir = 1.0
        self.vz_ema = self.z_ema = self.sr_ema = self.slip_level = 0.0

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        err, omega, z_slip, vz_slip = float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3])
        q = (float(obs[4]), float(obs[6]), float(obs[8]))
        fn = (float(obs[5]), float(obs[7]), float(obs[9]))
        sr = float(obs[10])
        q_stop = self.q_lim - 0.012

        # EMA-filtered slip detection (noise-robust + fast reaction to real slip)
        self.vz_ema = 0.60 * self.vz_ema + 0.40 * vz_slip
        self.z_ema = 0.60 * self.z_ema + 0.40 * z_slip
        self.sr_ema = 0.60 * self.sr_ema + 0.40 * sr
        vz_eff = max(0.0, self.vz_ema - 0.007)
        z_eff = max(0.0, self.z_ema - 0.007)
        sr_eff = max(0.0, self.sr_ema - 0.014)
        if vz_eff > 0.0 or z_eff > 0.0 or sr_eff > 0.0:
            inc = p["k_vz"] * vz_eff + p["k_z"] * z_eff + p["k_sr"] * sr_eff
            self.f_adapt = min(1.0, self.f_adapt + inc)
            self.slip_level = min(1.0, self.slip_level + 1.5 * inc)
        else:
            self.f_adapt = max(p["f_base"], self.f_adapt - 0.001)
            self.slip_level = max(0.0, self.slip_level - 0.008)

        emergency = (vz_eff > 0.015) or (vz_slip > 0.032)
        if abs(err) > 0.025:
            self.prev_dir = 1.0 if err >= 0.0 else -1.0
        d = self.prev_dir
        qp = [d * q[0], d * q[1], d * q[2]]
        max_qp = max(qp)

        need_settle = 2 if (self.slip_level > 0.15 or z_eff > 0.010) else 1
        fn_req = 0.65 if (self.slip_level > 0.15 or z_eff > 0.010) else p["fn_ready"]
        if self.settle > 0:
            self.settle -= 1

        # Physical stop check strictly uses real q_limit from env info
        can_finish = (abs(err) <= max(0.0, q_stop - max_qp - 0.012)) and (abs(err) < 0.62)

        if emergency:
            self.reset_idx = None
            self.settle = max(self.settle, need_settle + 1)
        elif self.reset_idx is not None:
            r = self.reset_idx
            if qp[r] <= -p["q_reset"] or (can_finish and qp[r] < 0.25):
                self.reset_idx = None
                self.settle = need_settle

        if self.reset_idx is None and self.settle == 0 and not emergency and not can_finish and min(fn) >= fn_req:
            hi_i = int(np.argmax(qp))
            if qp[hi_i] >= -0.05 or abs(err) > 0.35:
                self.reset_idx = hi_i

        # Final 3-finger sprint & CoM-compensated integral precision hold
        if self.reset_idx is None and (can_finish or abs(err) < 0.035 or (abs(err) < 0.12 and max_qp < q_stop - 0.03)):
            if abs(err) < 0.22:
                self.int_err = float(np.clip(self.int_err + err * self.dt, -0.50, 0.50))
                v_cmd = p["kp_hold"] * err + p["ki_hold"] * self.int_err - p["kd_hold"] * omega
            else:
                self.int_err *= 0.85
                v_cmd = p["kp_sprint"] * err - p["kd_sprint"] * omega
            v_cmd = float(np.clip(v_cmd, -1.0, 1.0))
            g = 1.0 if (emergency or self.settle > 0) else float(np.clip(self.f_adapt + 0.22, 0.45, 1.0))
            return np.array([
                0.0 if (qp[0] >= q_stop and d * v_cmd > 0) else v_cmd, 1.0 if fn[0] < 0.65 else g,
                0.0 if (qp[1] >= q_stop and d * v_cmd > 0) else v_cmd, 1.0 if fn[1] < 0.65 else g,
                0.0 if (qp[2] >= q_stop and d * v_cmd > 0) else v_cmd, 1.0 if fn[2] < 0.65 else g,
            ], dtype=np.float64)

        self.int_err *= 0.85
        v_raw = float(np.clip(p["kp_sprint"] * abs(err) - p["kd_sprint"] * (d * omega), 0.22, 1.0))
        if self.reset_idx is not None:
            r = self.reset_idx
            stance = [qp[i] for i in range(3) if i != r]
            q_hi_s, q_lo_s = max(stance), min(stance)
            rem_s = max(1.0, (qp[r] + p["q_reset"]) / (3.2 * self.dt) + need_settle)
            room = max(0.0, q_stop - q_hi_s)
            if q_hi_s - q_lo_s < 0.12 and q_lo_s > -0.10:
                room = min(room, max(0.08, p["q_stagger"] - q_lo_s))
            v_pace = min(p["v_gait_max"], p["pace_gain"] * room / (rem_s * self.dt * 3.2))
            v_drive = d * min(v_raw, max(0.24, v_pace))
            g_stance = 1.0
        else:
            v_drive = d * min(v_raw, 0.98)
            g_stance = 1.0 if (emergency or self.settle > 0) else float(np.clip(self.f_adapt + 0.30, 0.65, 1.0))

        act = np.zeros(6, dtype=np.float64)
        for i in range(3):
            if i == self.reset_idx:
                act[2 * i], act[2 * i + 1] = -d, -1.0
            else:
                act[2 * i] = 0.0 if (qp[i] >= q_stop and d * v_drive > 0.0) else v_drive
                act[2 * i + 1] = 1.0 if fn[i] < 0.65 else g_stance
        return act
