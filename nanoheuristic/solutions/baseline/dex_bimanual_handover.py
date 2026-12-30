"""Nano Baseline (22 SLOC): Dead-reckoning bimanual handover & vertical insert (no force compliance)."""

import numpy as np


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        lx, lz, _, rx, rz, _, ox, oz, _, _, held_l, held_r, hole_x, _, _, _ = obs
        if held_r > 0.5:
            ez = -0.13 if abs(rx - hole_x) < 0.02 else 0.16
            return np.clip([-2.0 * (lx + 0.4), 0.0, -1.0, 3.0 * (hole_x - rx), 2.5 * (ez - rz), 1.0], -1, 1)
        if held_l > 0.5:
            at_mid = abs(lx) < 0.03 and abs(lz - 0.30) < 0.03
            rg = 1.0 if (at_mid and abs(rx - lx) < 0.04) else -1.0
            return np.clip([3.0 * (0.0 - lx), 3.0 * (0.30 - lz), 1.0, 3.0 * (0.01 - rx), 3.0 * (0.30 - rz), rg], -1, 1)
        close_l = 1.0 if (abs(lx - ox) < 0.04 and abs(lz - oz) < 0.04) else -1.0
        return np.clip([3.5 * (ox - lx), 3.5 * (oz - lz), close_l, 2.0 * (0.04 - rx), 2.0 * (0.30 - rz), -1.0], -1, 1)
