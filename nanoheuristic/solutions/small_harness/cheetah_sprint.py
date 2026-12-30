"""Small+Harness (740 B): 6-Step Bounding Phase Gallop + Pitch Feedback on HalfCheetah-v5."""
import numpy as np

PARAMS = {"kp_lean": 12.5, "kp_h": 16.0}

# Compact 6-phase nominal drive table (hind/front alternating 300ms bound)
_BASE = np.array([
    [3.1, 1.7, 0.6, -2.0, -2.4, -0.7],
    [1.3, -1.5, -1.2, 0.4, 0.8, -1.1],
    [-3.1, -1.0, -1.4, -1.8, 1.6, -0.4],
    [-0.9, -1.2, -2.1, 2.5, 1.4, 0.5],
    [2.0, -2.4, 0.8, 0.9, -0.4, 0.1],
    [4.8, -1.8, 1.1, -1.1, -3.5, -1.6],
], dtype=np.float64)


class Policy:
    def act(self, obs, step):
        z, pitch = float(obs[0]), float(obs[1])
        vx, vz, omega = float(obs[8]), float(obs[9]), float(obs[10])
        lean = pitch + 0.03 * omega
        h = z + 0.08 + 0.028 * vz
        u = _BASE[step % 6].copy()
        u[0] += PARAMS["kp_lean"] * lean * (1.0 if step % 6 in (1, 5) else 0.3)
        u[1] -= PARAMS["kp_h"] * h * (1.0 if step % 6 >= 2 else -0.6)
        u[3] += 0.4 * PARAMS["kp_lean"] * lean
        u[4] += PARAMS["kp_h"] * h * (1.0 if step % 6 in (1, 3, 5) else -0.5)
        if z < -0.29 and vx < 1.8:
            p = np.array([-1.0, -1.0, -1.0, 0.4, 0.7, -0.8])
            return p if step % 4 == 0 else -p
        return np.tanh(u)
