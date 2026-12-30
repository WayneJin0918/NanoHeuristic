"""Small-Model Harness (~32 SLOC, verified SO(3) Z-yaw + 4-pole palm-gait primitives + AutoTuner) for dactyl_block."""

import math
import numpy as np

from nanoheuristic.primitives import adroit_act_norm, dactyl_palm_gait_project, quat_z_tilt_error

PARAMS = {
    "kp_wr1": 1.2,
    "cap_rad": 0.459,
    "period": 7.5,
    "y_ref": 0.871,
    "ky": 24.0
}


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        qa, qd = obs[156:160], obs[163:167]
        ze, tilt = quat_z_tilt_error(qa, qd)
        wrj1, x, y = float(obs[0]), float(obs[153]), float(obs[154])
        if (abs(ze) <= p["cap_rad"] and tilt < 0.62) or step >= 90:
            wr1 = adroit_act_norm(wrj1 - p["kp_wr1"] * ze + 0.04 * float(obs[53]), -0.1745, 0.3145)
            return np.array([
                wr1, 0.05, 0.0, 0.04, 0.04, 0.0, 0.04, 0.04, 0.0, 0.04, 0.04,
                -0.85, -0.5, -0.72, -0.72, -0.82, -0.82, 0.0, 0.0, 0.0,
            ], dtype=np.float64)
        go_ccw = (ze >= 0.0) or (ze < -2.1)
        th = 2.0 * math.atan2(float(qa[3]), float(qa[0])) + wrj1
        wr0_cmd = -0.15 - p["ky"] * (y - p["y_ref"])
        return dactyl_palm_gait_project(go_ccw, th, 2.0 * math.pi * step / p["period"], (x - 1.006) * 40.0, wr0_cmd)
