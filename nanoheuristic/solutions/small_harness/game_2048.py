"""Small-Model Harness (~28 SLOC, Corner-Locked Snake Gradient + Empty/Smoothness + AutoTuner) for game_2048."""

import numpy as np

from nanoheuristic.tasks.ctrl_game import step_2048_board

PARAMS = {
    "w_empty": 1.6900000000000002,
    "w_smooth": 1.1475
}
_SNAKE = np.array([[15, 14, 13, 12], [8, 9, 10, 11], [7, 6, 5, 4], [0, 1, 2, 3]], dtype=np.float64)


def _eval(b: np.ndarray) -> float:
    lg = np.where(b > 0, np.log2(np.maximum(b, 1)), 0.0)
    sm = -float(np.abs(np.diff(lg, axis=0)).sum() + np.abs(np.diff(lg, axis=1)).sum())
    return float((_SNAKE * lg).sum()) + PARAMS["w_empty"] * float((b == 0).sum()) + PARAMS["w_smooth"] * sm


class Game2048Policy:
    def select_action(self, board: np.ndarray, step: int) -> int:
        best_a, best_v = 0, -1e18
        for a in range(4):
            nb, gain, moved = step_2048_board(board, a)
            if moved:
                v = _eval(nb) + 0.02 * gain
                if v > best_v:
                    best_v, best_a = v, a
        return best_a
