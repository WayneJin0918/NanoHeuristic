"""Evolved Small-Model Harness Solution: 8-DoF 3D Quadruped Direct-Goal Holonomic Trot."""

from __future__ import annotations

import numpy as np

from nanoheuristic.primitives import quadruped_holonomic_trot

PARAMS = {"kp_h": 3.6, "kp_a": 4.0, "cap": 0.76}


class Policy:
    def reset(self, info=None) -> None:
        pass

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        xy, goal = obs[105:107], obs[107:109]
        d = goal - xy
        return quadruped_holonomic_trot(
            obs[:105], float(d[0]), float(d[1]), step,
            kp_h=PARAMS["kp_h"], kp_a=PARAMS["kp_a"], cap=PARAMS["cap"],
        )
