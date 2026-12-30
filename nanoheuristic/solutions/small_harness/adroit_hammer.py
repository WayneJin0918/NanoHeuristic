"""Small-Model Harness (~38 SLOC, verified 3D tool FK + eigengrasp primitives + AutoTuner) for adroit_hammer."""

import numpy as np

from nanoheuristic.primitives import (
    adroit_act_norm,
    adroit_wrist_cmd,
    euler_rigid_offset,
    shadowhand_tendon_synergy,
)

PARAMS = {
    "kp_z": 1.3325,
    "kp_strike": 1.3,
    "wr0_strike": -0.6075,
    "t_open": 18,
    "t_grasp": 9,
    "t_cycle": 38
}


class Policy:
    def __init__(self) -> None:
        self.reset({})

    def reset(self, info: dict) -> None:
        self.phase = 0

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        rx, ry = float(obs[0]), float(obs[1])
        palm, hamm, euler, nail = obs[33:36], obs[36:39], obs[39:42], obs[42:45]
        head = euler_rigid_offset(hamm, euler, (-0.20, 0.0, -0.04))
        t_grasp_end = int(p["t_open"] + p["t_grasp"])

        if step < int(p["t_open"]):
            u_rx = 0.4 * rx - 2.2 * float(hamm[2] + 0.008 - palm[2])
            u_ry, wr1_d, wr0_d, close = 0.4 * ry + 1.3 * (-0.05 - ry), 0.175, -rx - 0.12, False
        elif step < t_grasp_end:
            u_rx = 0.4 * rx - 2.0 * float(hamm[2] - 0.005 - palm[2])
            u_ry, wr1_d, wr0_d, close = 0.4 * ry + 1.3 * (-0.05 - ry), 0.175, 0.05, True
        else:
            striking = ((step - t_grasp_end) % int(p["t_cycle"])) >= int(0.45 * p["t_cycle"])
            err_z = float(nail[2] + 0.005 - head[2])
            u_rx = 0.4 * rx - p["kp_z"] * err_z
            u_ry = 0.4 * ry + (p["kp_strike"] * (-0.30 - ry) if striking else 1.2 * (-0.05 - ry))
            wr1_d = -0.52 if striking else 0.175
            wr0_d, close = (p["wr0_strike"] if striking else -0.05), True

        a = np.zeros(26, dtype=np.float64)
        a[0] = adroit_act_norm(u_rx, -0.075, 0.325)
        a[1] = adroit_act_norm(u_ry, 0.0, 0.30)
        a[2], a[3] = adroit_wrist_cmd(wr1_d, wr0_d)
        a[4:26] = shadowhand_tendon_synergy(close=close, spread=(0.30 if step >= t_grasp_end else 0.0))
        return a
