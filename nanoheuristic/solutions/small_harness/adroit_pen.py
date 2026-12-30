"""Small-Model Harness (~28 SLOC, verified S^2 geodesic + tripod synergy primitives + AutoTuner) for adroit_pen."""

import numpy as np

from nanoheuristic.primitives import adroit_pen_synergy_project, s2_geodesic_error

PARAMS = {
    "k_geo": 1.0,
    "k_w": 0.216,
    "k_pe": 19.575,
    "drop_z": 0.184,
    "drop_boost": 24.0
}


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        ori, des = obs[33:36], obs[36:39]
        dot, geo = s2_geodesic_error(ori, des)
        w = np.clip(obs[30:33] * p["k_w"], -1.5, 1.5)
        pe = np.clip(obs[39:42] * p["k_pe"], -1.5, 1.5)
        boost = max(0.0, (p["drop_z"] - float(obs[26])) * p["drop_boost"])
        return adroit_pen_synergy_project(dot, p["k_geo"] * geo, des - ori, w, pe, drop_boost=boost)
