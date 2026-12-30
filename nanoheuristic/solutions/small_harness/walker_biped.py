"""Small+Harness (890 B): Kinematic Heel-Clearance Bipedal Reflex on Walker2d-v5."""
import numpy as np

PARAMS = {"v_ref": 7.0, "kp_pitch": 1.8}


class Policy:
    def act(self, obs, step):
        z, pitch = float(obs[0]), float(obs[1])
        vx, vz, spin = float(obs[8]), float(obs[9]), float(obs[10])
        hip, knee, ankle = obs[2:8].reshape(2, 3).T
        dh, dk, da = obs[11:17].reshape(2, 3).T
        h, lean, slow = z - 1.13, pitch + 0.04 * spin, PARAMS["v_ref"] - vx
        thigh = hip - pitch
        shin = thigh + knee
        reach = 0.45 * np.sin(thigh) + 0.50 * np.sin(shin)
        gap = (z - 0.20 * np.cos(pitch) - 0.45 * np.cos(thigh) - 0.50 * np.cos(shin)) + 0.20 * np.minimum(0.0, np.sin(shin + ankle)) - 0.06
        load = np.clip(1.0 - 8.0 * gap, 0.0, 1.0)
        start = np.array([1.0, -1.0]) * max(0.0, 1.0 - step / 25.0)
        lead = np.tanh(3.0 * (reach - reach[::-1]))
        sw = np.tanh(2.0 * ((hip + 0.038 * dh) - (hip + 0.038 * dh)[::-1]))
        drive = -3.0 * hip - 1.9 * knee - 0.1 * dk + 1.86 * knee[::-1] - 3.38 * reach[::-1] - (0.99 + PARAMS["kp_pitch"] * pitch - 0.094 * slow) + load * (1.1 - 1.85 * lean + vz) + lead * (2.95 * lean - 2.43 * h + 1.06 * knee + 1.73 * ankle) + sw * (0.8 + 0.96 * knee - 1.05 * ankle)
        bend = 1.28 * hip - 1.9 * knee + 1.04 * ankle - 0.22 * dk - 0.72 * knee[::-1] - 4.46 * pitch - 1.74 * start - load * (0.76 + 1.42 * thigh - 13.5 * h - 1.12 * lean - 0.85 * vz) + lead * (1.7 * lean - 13.3 * h - 0.42 * slow + 0.99 * knee + 1.06 * ankle) - 0.62 * sw
        toe = 0.68 * knee + 1.83 * knee[::-1] + 0.90 * start - load * (0.24 - 1.29 * ankle - 6.28 * h + 2.01 * lean - 0.36 * slow) - lead * (1.10 - 1.02 * lean + 1.79 * h - 2.79 * ankle) + sw * (0.86 - 1.06 * knee - 1.96 * ankle)
        return np.tanh(np.stack([drive, bend, toe], axis=1).ravel())
