"""Nano Baseline (8 SLOC): Center-closest empty cell heuristic for 7x7 Hex."""

import numpy as np


class HexPolicy:
    def select_move(self, board: np.ndarray, player: int, step: int) -> tuple[int, int]:
        rs, cs = np.where(board == 0)
        i = int(np.argmin(np.abs(rs - 3) + np.abs(cs - 3)))
        return int(rs[i]), int(cs[i])
