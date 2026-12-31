import numpy as np


class Policy:
    def reset(self, info=None):
        pass

    def act(self, obs: np.ndarray, step: int) -> np.ndarray:
        return 0.35 * np.sin(0.5 * step + np.arange(8, dtype=np.float64))
