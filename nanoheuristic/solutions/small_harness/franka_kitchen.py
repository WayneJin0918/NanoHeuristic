"""Evolved Small-Model Harness Solution: 9-DoF 3D Franka Panda Kitchen (2-Appliance IK Chain)."""

from __future__ import annotations

import numpy as np

from nanoheuristic.primitives import panda_dls_ik, panda_microwave_handle

PARAMS = {"gain": 8.0, "pull_arc": 0.40}


class Policy:
    def reset(self, info=None) -> None:
        self.st = 0
        self.m_done = False

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        q7, micro_q, ket_xy = obs[:7], float(obs[31]), obs[32:34]
        if micro_q <= -0.74:
            self.m_done = True
        hm = panda_microwave_handle(micro_q)
        if not self.m_done:
            if self.st == 0:
                tgt, g = hm + np.array([0.02, 0.01, 0.0]), 1.0
                ee, dq = panda_dls_ik(q7, tgt, gain=PARAMS["gain"])
                if np.linalg.norm(ee - tgt) < 0.036:
                    self.st = 1
                return np.concatenate([dq, [g, g]])
            tgt, g = panda_microwave_handle(micro_q - PARAMS["pull_arc"]), -1.0
            ee, dq = panda_dls_ik(q7, tgt, gain=PARAMS["gain"])
            if np.linalg.norm(ee - hm) > 0.13:
                self.st = 0
            return np.concatenate([dq, [g, g]])
        tgt = np.array([-0.23, min(0.76, float(ket_xy[1]) + 0.12), 1.77])
        _, dq = panda_dls_ik(q7, tgt, gain=PARAMS["gain"])
        return np.concatenate([dq, [-1.0, -1.0]])
