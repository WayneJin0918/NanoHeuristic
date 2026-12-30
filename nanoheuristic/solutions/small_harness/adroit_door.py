"""Small-Model Harness (~28 SLOC, 3-phase latch & pull + AutoTuner) for 28-DoF adroit_door."""

import numpy as np

PARAMS = {
    "kp_z": 4.32,
    "kp_xy": 2.04,
    "roll_latch": 1.1475,
    "pull_z": -0.95,
    "grip": 0.72
}


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        a = np.zeros(28, dtype=np.float64)
        q, latch, d_err = obs[:6], obs[27], obs[35:38]
        dist = float(np.linalg.norm(d_err))
        a[0:4] = 0.4 * q[:4]  # Adroit arm equilibrium bias
        if dist > 0.105 and step < 55:
            a[0] += float(np.clip(-PARAMS["kp_z"] * (d_err[1] + 0.03), -0.8, 0.8))
            a[1] += float(np.clip(-PARAMS["kp_xy"] * d_err[2], -0.6, 0.6))
            a[2] += float(np.clip(PARAMS["kp_xy"] * d_err[0], -0.6, 0.6))
            a[6:23] = -0.5
        elif latch < 0.75 and step < 115:
            a[6:23] = PARAMS["grip"]
            a[23:28] = 0.55
            a[3] = PARAMS["roll_latch"]
            a[1] -= 0.45
        else:
            a[6:23] = PARAMS["grip"] + 0.15
            a[3] = PARAMS["roll_latch"]
            a[0] = PARAMS["pull_z"]
            a[2] = -0.65
        return np.clip(a, -1.0, 1.0)
