"""Small+Harness (1.2 KB): Weight-Bearing Hip Reaction Walk Reflex on 17-DoF 3D Humanoid-v5."""
import math
import numpy as np
from nanoheuristic.primitives import support_reaction_torque

PARAMS = {"hz": 2.83, "hip_amp": 0.55, "knee_lift": 1.63}


class Policy:
    def act(self, obs, step):
        p = PARAMS
        h, w, x, y, z = (float(v) for v in obs[:5])
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (z * z + y * y))
        q, dq = obs[5:22], obs[28:45]
        vx, vy, vz, wx, wy, wz = (float(v) for v in obs[22:28])
        t = step * 0.015
        ramp = min(1.0, t / 0.85)
        clk = -0.166 + p["hz"] * t
        legs = np.array([clk % 1.0, (clk + 0.5) % 1.0])
        ph = np.pi * np.where(legs < 0.546, legs / 0.546, 1.0 + (legs - 0.546) / 0.454)
        sup = np.clip(0.5 + 2.0 * np.sin(ph), 0.0, 1.0)
        sup /= max(1.0, float(sup.sum()))
        sw, side = 1.0 - sup, np.array([1.0, -1.0])
        stride = ramp * np.cos(ph - 0.065)
        hip = -0.49 - p["hip_amp"] * stride - (pitch + q[1]) - sw * 0.34 * (vx - 0.45 * ramp)
        knee = -0.69 - ramp * p["knee_lift"] * (np.maximum(0.0, -np.sin(ph + 0.11)) ** 0.96)
        lat = -0.006 + side * (sw * 0.27 * vy - (roll + q[2]))
        tq = np.zeros(17)
        for j, ang, kp, kd, rxn, sgn in (
            ([3, 7], lat, 150.0, 4.3, 332.0 * roll + 49.0 * wx, side),
            ([4, 8], 0.0, 150.0, 4.3, 61.0 * yaw + 4.8 * wz, side),
            ([5, 9], hip, 161.0, 14.3, 276.0 * (pitch + 0.02) + 11.2 * wy, 1.0),
        ):
            tq[j] = support_reaction_torque(kp * (ang - q[j]) - kd * dq[j], 0.93 * sup, rxn, sgn)
        tq[[6, 10]] = 197.0 * (knee - q[[6, 10]]) - 3.9 * dq[[6, 10]] + sup * (148.0 * (1.10 - h) - 17.8 * vz)
        tq[:3] = -280.0 * q[[1, 0, 2]] - 5.4 * dq[[1, 0, 2]]
        tq[0] += 59.8
        tq[11:] = -12.0 * q[11:] - 2.0 * dq[11:]
        tq[[12, 15]] += 11.3 * side * stride
        tq[[13, 16]] += 4.1
        gear = np.array([100] * 3 + [100, 100, 300, 200] * 2 + [25] * 6, dtype=np.float64)
        return np.clip(tq / gear, -0.4, 0.4)
