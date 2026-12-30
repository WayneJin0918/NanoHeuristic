"""Small-Model Harness (~25 SLOC, quaternion Z-error + cyclic palm-finger wave + AutoTuner) for dactyl_block."""

import math
import numpy as np

PARAMS = {
    "kw_z": 1.8,
    "gait_amp": 0.42,
    "cup": 0.27,
    "freq": 0.698625
}


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        qa, qd = obs[156:160], obs[163:167]
        # Relative quaternion Z-axis signed error: q_des * conj(q_ach)
        qw = qd[0] * qa[0] + qd[1] * qa[1] + qd[2] * qa[2] + qd[3] * qa[3]
        qz = qd[3] * qa[0] - qd[0] * qa[3] + qd[1] * qa[2] - qd[2] * qa[1]
        z_err = 2.0 * math.atan2(qz, abs(qw) + 1e-8) * (1.0 if qw >= 0 else -1.0)
        d = 1.0 if z_err >= 0 else -1.0
        a = np.full(20, PARAMS["cup"], dtype=np.float64)
        a[0] = float(np.clip(PARAMS["kw_z"] * z_err, -0.9, 0.9))
        a[1] = 0.08
        if abs(z_err) > 0.14:
            ph = PARAMS["freq"] * step
            a[2], a[5], a[8], a[12] = [d * PARAMS["gait_amp"] * math.cos(ph + k * 0.7) for k in range(4)]
            a[3] = PARAMS["cup"] + 0.25 * math.sin(ph)
            a[15] = -d * PARAMS["gait_amp"] * math.cos(ph)
        return np.clip(a, -1.0, 1.0)
