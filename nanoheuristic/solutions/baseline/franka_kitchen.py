import numpy as np


class Policy:
    def reset(self, info=None):
        pass

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        q_nom = np.array([0.1, -1.6, 1.7, -2.3, 0.2, 0.7, 1.5])
        return np.concatenate([np.clip(0.8 * (q_nom - obs[:7]), -1.0, 1.0), [1.0, 1.0]])
