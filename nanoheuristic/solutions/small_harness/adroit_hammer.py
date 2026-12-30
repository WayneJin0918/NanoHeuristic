"""Small-Model Harness (~26 SLOC, lower-grasp-lift-swing + AutoTuner) for 26-DoF adroit_hammer."""

import numpy as np

PARAMS = {"down_rx": -0.32, "lift_rx": 0.35, "swing_ry": -0.65, "grip": 0.82}


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        a = np.zeros(26, dtype=np.float64)
        palm, hamm, nail = obs[33:36], obs[36:39], obs[42:45]
        if step < 32:
            a[0] = PARAMS["down_rx"] + 2.0 * (hamm[2] - palm[2])
            a[1] = 2.0 * (hamm[0] - palm[0])
            a[2] = 0.35
            a[4:21] = -0.6
        elif step < 58:
            a[0] = PARAMS["down_rx"]
            a[4:21] = PARAMS["grip"]
            a[21:26] = [0.6, 0.7, 0.3, 0.4, -0.7]
        elif step < 105:
            a[0] = PARAMS["lift_rx"]
            a[1] = 1.8 * (nail[0] - hamm[0])
            a[4:21] = PARAMS["grip"]
            a[21:26] = [0.6, 0.7, 0.3, 0.4, -0.7]
        else:
            strike = (step % 28) < 14
            a[0] = 0.15 if strike else PARAMS["lift_rx"]
            a[1] = PARAMS["swing_ry"] if strike else 0.15
            a[2] = -0.85 if strike else 0.25
            a[4:21] = PARAMS["grip"] + 0.1
            a[21:26] = [0.6, 0.7, 0.3, 0.4, -0.7]
        return np.clip(a, -1.0, 1.0)
