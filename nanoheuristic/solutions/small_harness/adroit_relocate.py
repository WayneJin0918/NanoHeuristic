"""Small-Model Harness (~26 SLOC, hover-cage-servo + AutoTuner) for 30-DoF adroit_relocate."""

import numpy as np

PARAMS = {
    "kp_reach": 3.0,
    "kp_carry": 4.59,
    "z_bias": 0.22,
    "grip": 0.68
}


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        a = np.zeros(30, dtype=np.float64)
        q, d_po, d_ot = obs[:6], obs[30:33], obs[36:39]
        a[:6] = 0.4 * q
        if step < 42:
            hover = np.array([d_po[0], d_po[1], d_po[2] - (0.06 if step < 22 else -0.01)])
            a[0] += float(np.clip(-PARAMS["kp_reach"] * hover[0], -0.7, 0.7))
            a[1] += float(np.clip(-PARAMS["kp_reach"] * hover[1], -0.7, 0.7))
            a[2] += float(np.clip(-PARAMS["kp_reach"] * hover[2], -0.7, 0.7))
            a[7] = -q[3]
            a[8:25] = -0.65
        else:
            a[8:25] = PARAMS["grip"]
            a[25:30] = [0.55, 0.65, 0.2, 0.3, -0.6]
            if step >= 56:
                a[0] += float(np.clip(-PARAMS["kp_carry"] * d_ot[0], -0.8, 0.8))
                a[1] += float(np.clip(-PARAMS["kp_carry"] * d_ot[1], -0.8, 0.8))
                a[2] += float(np.clip(-PARAMS["kp_carry"] * d_ot[2] + PARAMS["z_bias"], -0.8, 0.8))
        return np.clip(a, -1.0, 1.0)
