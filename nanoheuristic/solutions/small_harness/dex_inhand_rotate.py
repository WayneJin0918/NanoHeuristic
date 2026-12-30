"""Small-Model Harness (Verified 3-Phase Finger Gait Primitive + AutoTuner) for dex_inhand_rotate."""

from __future__ import annotations

import numpy as np

from nanoheuristic.primitives import finger_gait_step

PARAMS = {
    "cycle_steps": 10,
    "drive_speed": 0.71415,
    "base_grip": 0.45,
    "slip_gain": 2.8,
    "kp_hold": 2.2,
    "kd_hold": 0.22
}


class Policy:
    def reset(self, info: dict) -> None:
        pass

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        q = np.array([obs[4], obs[6], obs[8]], dtype=np.float64)
        slip = max(0.0, float(obs[10])) + max(0.0, float(obs[3]))
        return finger_gait_step(
            q, float(obs[0]), float(obs[1]), slip, step,
            cycle_steps=int(PARAMS["cycle_steps"]),
            drive_speed=float(PARAMS["drive_speed"]),
            base_grip=float(PARAMS["base_grip"]),
            slip_gain=float(PARAMS["slip_gain"]),
            kp_hold=float(PARAMS["kp_hold"]),
            kd_hold=float(PARAMS["kd_hold"]),
        )
