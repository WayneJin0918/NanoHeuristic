"""Pure-Code Oracle for 17-DoF 3D Humanoid-v5: Newton's 3rd Law Stance-Hip Reaction & Push-Recovery Sprint."""
from __future__ import annotations

import numpy as np


def _support_torque(servo: np.ndarray, balance: np.ndarray, reaction: np.ndarray, sign: np.ndarray | int = 1) -> np.ndarray:
    return servo + balance * sign * (reaction - (sign * servo).sum(axis=0))


class Policy:
    def reset(self, info: dict | None = None) -> None:
        pass

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        o = obs.reshape(1, -1)
        height, w, x, y, z = o[:, :5].T
        roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (z * z + y * y))
        q = o[:, 5:22].T
        vx, vy, vz, wx, wy, wz = o[:, 22:28].T
        dq = o[:, 28:45].T

        dt = 0.015
        t = step * dt
        ramp = min(1.0, t / 0.849)
        walk = min(1.0, max(0.0, (t - 2.0) / 2.0))
        run = min(1.0, max(0.0, (t - 4.0) / 2.0))

        def target(a: float, b: float, c: float) -> float:
            return a + walk * (b - a) + run * (c - b)

        cycle = -1.045 / (2.0 * np.pi) + 2.83008 * t + (2.8756 - 2.83008) * walk * (t - 2.0 - walk) + (1.0 / (22.0 * dt) - 2.8756) * run * (t - 4.0 - run)
        se = vx - 4.702
        pe = 0.004554 + 0.00307 * se + 0.3381 * (height - 1.135) + 0.02838 * (pitch + 0.135)
        clk = cycle + run * np.clip(pe, -0.045, 0.045)
        legs = np.stack((clk, clk + 0.5)) % 1.0
        st = 0.5458 - 0.0685 * run
        ph = np.pi * np.where(legs < st, legs / st, 1.0 + (legs - st) / (1.0 - st))
        sup = np.clip(0.5 + 2.0 * np.sin(ph + 0.0661 * run), 0.0, 1.0)
        sup /= np.maximum(1.0, sup.sum(axis=0))
        sw = 1.0 - sup
        side = np.array([[1.0], [-1.0]])

        stride = ramp * np.cos(ph - 0.0647 - 0.1515 * run)
        hip = target(-0.493, -0.492, -0.051) - target(0.549, 0.579, 0.844) * stride - (pitch + q[1]) - sw * target(0.337, 0.339, 0.519) * (vx - 0.445 * ramp)
        lift = np.maximum(0.0, -np.sin(ph + 0.1077 - 0.2494 * run)) ** (0.964 + 0.2935 * run)
        knee = (target(-0.681, -0.739, -0.774) - run * 0.0341 * se) - ramp * target(1.631, 1.674, 2.306) * lift
        lat = -0.0057 + side * (sw * 0.268 * vy - (roll + q[2]))

        lean, th = target(-0.0178, -0.0954, 0.076), target(1.106, 1.090, 1.036)
        bal = 0.9333 * sup
        tq = np.empty_like(q)
        for jnts, ang, kp, kd, rxn, sgn in (
            ([3, 7], lat, 149.6, 4.302, 332.5 * roll + 49.09 * wx, side),
            ([4, 8], 0.0, 149.6, 4.302, 61.12 * yaw + 4.789 * wz, side),
            ([5, 9], hip, 160.9, 14.28, 276.5 * (pitch - lean) + 11.22 * wy, 1),
        ):
            tq[jnts] = _support_torque(kp * (ang - q[jnts]) - kd * dq[jnts], bal, rxn, sgn)
        tq[[6, 10]] = 197.2 * (knee - q[[6, 10]]) - 3.936 * dq[[6, 10]] + sup * (147.2 * (th - height) - 17.79 * vz)
        tq[:3] = -279.7 * q[[1, 0, 2]] - 5.429 * dq[[1, 0, 2]]
        tq[0] += 279.7 * 0.2137
        tq[11:] = -12.0 * q[11:] - 2.0 * dq[11:]
        tq[[12, 15]] += 12.0 * side * 0.944 * stride
        tq[[13, 16]] += 12.0 * 0.339
        gear = np.array([100] * 3 + [100, 100, 300, 200] * 2 + [25] * 6, dtype=np.float64)
        return np.clip((tq.T / gear)[0], -0.4, 0.4)
