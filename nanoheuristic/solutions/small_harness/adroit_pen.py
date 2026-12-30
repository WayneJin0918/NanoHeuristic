"""Small-Model Harness (~24 SLOC, tripod cradle + cross-product wrist/thumb roll + AutoTuner) for adroit_pen."""

import numpy as np

PARAMS = {
    "cradle": -0.11999999999999998,
    "kw_pitch": 2.16,
    "kw_yaw": 0.8287500000000001,
    "k_roll": 1.009125,
    "kd": 0.06999999999999999
}


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        ang_vel, cur_o, des_o = obs[30:33], obs[33:36], obs[36:39]
        rot_ax = np.cross(cur_o, des_o)
        a = np.full(24, PARAMS["cradle"], dtype=np.float64)
        a[0] = PARAMS["kw_yaw"] * rot_ax[2] - PARAMS["kd"] * ang_vel[2]
        a[1] = PARAMS["kw_pitch"] * rot_ax[0] - PARAMS["kd"] * ang_vel[0] + (0.25 if obs[26] < 0.16 else 0.0)
        # Differential finger abduction & thumb rolling
        for idx in (2, 6, 10, 15):
            a[idx] = PARAMS["k_roll"] * rot_ax[2]
        a[19:24] = [0.35 + PARAMS["k_roll"] * rot_ax[1], 0.35, 0.0, -0.1, -0.35]
        return np.clip(a, -1.0, 1.0)
