"""Pure-Code Oracle for Walker2d-v5: Forward-Kinematics Foot-Clearance & Opposite-Leg Crossover Runner."""
from __future__ import annotations

import numpy as np


class Policy:
    def reset(self, info: dict | None = None) -> None:
        pass

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        o = obs.reshape(1, -1)
        z, pitch = o[:, :2].T
        vx, vz, spin = o[:, 8:11].T
        hip, knee, ankle = o[:, 2:8].reshape(-1, 2, 3).T
        dh, dk, da = o[:, 11:].reshape(-1, 2, 3).T
        h, lean, slow = z - 1.13, pitch + 0.04 * spin, 7.0 - vx
        thigh = hip - pitch
        shin = thigh + knee
        reach = 0.45 * np.sin(thigh) + 0.50 * np.sin(shin)
        heel = z - 0.20 * np.cos(pitch) - 0.45 * np.cos(thigh) - 0.50 * np.cos(shin)
        load = np.clip(1.0 - 8.0 * (heel + 0.20 * np.minimum(0.0, np.sin(shin + ankle)) - 0.06), 0.0, 1.0)
        start = np.array([[1.0], [-1.0]]) * max(0.0, 1.0 - step / 25.0)
        lead = np.tanh(3.0 * (reach - reach[::-1]))
        sw = np.tanh(2.0 * ((hip + 0.0375 * dh) - (hip + 0.0375 * dh)[::-1]))

        drive = (
            -2.989 * hip - 1.903 * knee - 0.103 * dk
            + 1.858 * knee[::-1] + 0.08134 * dk[::-1] - 0.02659 * da[::-1] - 3.375 * reach[::-1]
            - (0.9855 + 1.798 * pitch - 0.094 * slow + 0.1444 * spin)
            + load * (1.104 + 0.1501 * dk - 1.854 * lean + 1.015 * vz)
            + load[::-1] * (1.782 * lean - 0.2242 * slow)
            + lead * (2.946 * lean - 2.43 * h - 0.1287 * vz + 1.06 * knee + 1.73 * ankle)
            + sw * (0.7989 + 0.9646 * knee - 1.047 * ankle)
        )
        bend = (
            1.277 * hip - 1.896 * knee + 1.035 * ankle - 0.2236 * dk - 0.03687 * da
            - (0.7231 * knee[::-1] + 0.3914 * ankle[::-1] - 0.2525 * dh[::-1])
            - (4.462 * pitch - 0.2117 * slow + 0.2027 * vz + 0.1621 * spin) - 1.74 * start
            - load * (0.7559 + 1.422 * thigh - 0.3005 * ankle - 13.52 * h - 1.124 * lean - 0.8521 * vz)
            - load[::-1] * (1.025 - 1.399 * lean)
            + lead * (1.698 * lean - 13.34 * h - 1.216 * vz - 0.4182 * slow + 0.9865 * knee + 1.061 * ankle)
            - sw * (0.6197 + 0.3054 * ankle)
        )
        toe = (
            0.6828 * knee + 0.06861 * dk - 0.07498 * da
            + 0.1718 * hip[::-1] + 1.827 * knee[::-1] - 0.01278 * dk[::-1] + 0.09559 * spin + 0.9042 * start
            - load * (0.2436 - 1.289 * ankle - 6.285 * h + 2.014 * lean - 0.6747 * vz - 0.3592 * slow)
            - 0.1721 * slow * load[::-1]
            - lead * (1.104 - 1.02 * lean + 1.793 * h + 0.2928 * vz + 0.6044 * knee - 2.788 * ankle)
            + sw * (0.8552 - 1.055 * knee - 1.956 * ankle)
        )
        return np.tanh(np.stack((drive, bend, toe)).T.reshape(-1, 6))[0]
