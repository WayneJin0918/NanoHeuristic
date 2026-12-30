"""Small-Model Harness (~16 SLOC, verified Raibert cyclic hopping primitive + AutoTuner) for loco_hopper."""

import numpy as np

from nanoheuristic.primitives import raibert_hopper_step

PARAMS = {
    "period": 42.5,
    "v_tgt": 1.1765,
    "kp_p": 3.83,
    "ft_amp": 0.76
}


class Policy:
    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        p = PARAMS
        return raibert_hopper_step(obs, step, period=p["period"], v_tgt=p["v_tgt"], kp_p=p["kp_p"], ft_amp=p["ft_amp"])
