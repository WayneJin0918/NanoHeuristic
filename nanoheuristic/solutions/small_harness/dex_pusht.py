"""Small-Model Harness (Verified Orbiting Push-T Primitive + AutoTuner) for dex_pusht."""

from __future__ import annotations

import math

import numpy as np

from nanoheuristic.primitives import pusht_orbit_velocity

PARAMS = {
    "push_back": 0.47584125,
    "rot_lever": 0.11,
    "safe_r": 0.534448125,
    "push_gain": 6.26666625
}


class Policy:
    def reset(self, info: dict) -> None:
        pass

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        px, py, _, _, bx, by, cb, sb, gx, gy, cg, sg = obs
        return pusht_orbit_velocity(
            px, py, bx, by, math.atan2(sb, cb), gx, gy, math.atan2(sg, cg),
            push_back=PARAMS["push_back"],
            rot_lever=PARAMS["rot_lever"],
            safe_r=PARAMS["safe_r"],
            push_gain=PARAMS["push_gain"],
        )
