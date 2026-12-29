"""Baseline-Naive heuristic for Game-HexGrid: center-first empty cell."""

from __future__ import annotations

import numpy as np


class HexPolicy:
    def select_move(self, board: np.ndarray, player: int, step: int) -> tuple[int, int]:
        n = board.shape[0]
        mid = n // 2
        best = None
        best_dist = 999
        for r in range(n):
            for c in range(n):
                if board[r, c] == 0:
                    d = abs(r - mid) + abs(c - mid)
                    if d < best_dist:
                        best_dist = d
                        best = (r, c)
        assert best is not None
        return best
