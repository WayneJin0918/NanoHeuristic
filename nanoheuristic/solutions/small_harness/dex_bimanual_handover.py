"""Small-Model Harness (Safe Handover + Chamfer Force Compliance + AutoTuner) for dex_bimanual_handover."""

from __future__ import annotations

import math

import numpy as np

PARAMS = {
    "lead_t": 0.08,
    "comp_gain": 0.028,
    "search_amp": 0.022,
    "press_vz": -1.15273125
}


class Policy:
    def reset(self, info: dict) -> None:
        self.x_corr = 0.0
        self.jam_steps = 0

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        lx, lz, _, rx, rz, _, ox, oz, ovx, _, held_l, held_r, hole_x, fx_c, fz_c, _ = obs

        # Phase 3: Right holds peg -> compliant chamfer-guided insertion
        if held_r > 0.5:
            if held_l > 0.5:
                return np.array([-1.0, 0.0, -1.0, 0.0, 0.0, 1.0], dtype=np.float64)
            if fz_c > 0.08:
                if abs(fx_c) > 0.05:
                    self.x_corr += PARAMS["comp_gain"] * fx_c
                else:
                    self.jam_steps += 1
                    self.x_corr = PARAMS["search_amp"] * math.sin(0.45 * self.jam_steps)
            tx = hole_x + self.x_corr
            vz = PARAMS["press_vz"] if abs(rx - tx) < 0.035 else 2.5 * (0.14 - rz)
            return np.clip([-1.0, 0.0, -1.0, 4.0 * (tx - rx), vz, 1.0], -1.0, 1.0)

        # Phase 2: Left holds part -> bring to (0.0, 0.30) and close Right before releasing Left
        if held_l > 0.5:
            dist_mid = math.hypot(lx - 0.0, lz - 0.30)
            rg = 1.0 if (dist_mid < 0.035 and math.hypot(rx - lx, rz - lz) < 0.045) else -1.0
            return np.clip([3.5 * (0.0 - lx), 3.5 * (0.30 - lz), 1.0, 3.5 * (lx - rx), 3.5 * (lz - rz), rg], -1.0, 1.0)

        # Phase 1: Dynamic intercept in Left workspace + pre-stage Right near handover
        tx_l = min(0.04, ox + PARAMS["lead_t"] * ovx)
        close_l = 1.0 if math.hypot(lx - ox, lz - oz) < 0.048 else -1.0
        return np.clip([4.0 * (tx_l - lx), 4.0 * (oz - lz), close_l, 2.5 * (0.03 - rx), 2.5 * (0.30 - rz), -1.0], -1.0, 1.0)
