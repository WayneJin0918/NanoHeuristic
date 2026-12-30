"""Small-Model Harness (Tactile Stiffness Probe + Slip Reflex + AutoTuner) for dex_tactile_grasp."""

from __future__ import annotations

import numpy as np

PARAMS = {
    "probe_fn": 4.2,
    "slip_integ": 11.7,
    "lat_gain": 1.8,
    "lift_kp": 2.97,
    "soft_cap_scale": 1.56
}


class Policy:
    def reset(self, info: dict) -> None:
        self.f_des = PARAMS["probe_fn"]
        self.f_cap = 30.0

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        _, _, z_err, _, contact, fn_norm, v_slip, deform_cm, lat_acc_n, _ = obs
        fn = max(0.0, float(fn_norm) * 32.0)

        if contact < 0.5:
            return np.array([0.0, -0.65], dtype=np.float64)

        # Estimate object stiffness k ~ fn / deform_cm to protect soft fragile objects!
        if fn > 2.0 and deform_cm > 0.05:
            k_est = fn / deform_cm  # soft ~ 2..3.5, medium ~ 6..9, rigid ~ 15..25
            self.f_cap = float(np.clip(PARAMS["soft_cap_scale"] * k_est + 2.5, 7.8, 30.0))

        if v_slip > 0.003:
            self.f_des = min(self.f_cap, self.f_des + PARAMS["slip_integ"] * v_slip)
        else:
            self.f_des = max(3.2, self.f_des - 0.015)

        f_cmd = min(self.f_cap, self.f_des + PARAMS["lat_gain"] * abs(lat_acc_n))
        grip_u = float(np.clip(2.0 * (f_cmd / 32.0) - 1.0, -1.0, 1.0))
        lift_u = float(np.clip(PARAMS["lift_kp"] * z_err, -0.85, 0.85)) if step >= 10 else 0.0
        return np.array([lift_u, grip_u], dtype=np.float64)
