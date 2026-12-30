"""Nano Baseline (6 SLOC): Fixed cyclic move-priority `(Left, Down, Right, Up)` for 4x4 2048."""

import numpy as np


class Game2048Policy:
    def select_action(self, board: np.ndarray, step: int) -> int:
        return (2, 1, 3, 0)[step % 4]
