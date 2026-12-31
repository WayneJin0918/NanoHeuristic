import numpy as np


class PdeSolver:
    def solve(self, u0_batch: np.ndarray, nu_batch: np.ndarray) -> np.ndarray:
        u = u0_batch.astype(np.float64).copy()
        dx = 2.0 * np.pi / u.shape[1]
        for _ in range(34):
            dt = 0.85 / 34.0
            ux = (np.roll(u, -1, 1) - np.roll(u, 1, 1)) / (2.0 * dx)
            uxx = (np.roll(u, -1, 1) - 2.0 * u + np.roll(u, 1, 1)) / (dx * dx)
            u = np.clip(u + dt * (-u * ux + nu_batch[:, None] * uxx), -4.0, 4.0)
        return u.astype(np.float32)
