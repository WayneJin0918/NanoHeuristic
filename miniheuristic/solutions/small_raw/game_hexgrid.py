"""HexPolicy for Game-HexGrid using fast connectivity and defense heuristic."""

from __future__ import annotations

import numpy as np

HEX_DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))


class HexPolicy:
    def select_move(self, board: np.ndarray, player: int, step: int) -> tuple[int, int]:
        n = board.shape[0]
        mid = n // 2
        empty = [(r, c) for r in range(n) for c in range(n) if board[r, c] == 0]
        if not empty:
            return (0, 0)
        if step == 0 and board[mid, mid] == 0:
            return (mid, mid)

        best_score = -999.0
        best_move = empty[0]

        for r, c in empty:
            score = - (abs(r - mid) + abs(c - mid)) * 0.1
            # Check adjacency to own and opponent stones
            for dr, dc in HEX_DIRS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n:
                    if board[nr, nc] == player:
                        score += 2.0
                    elif board[nr, nc] == -player:
                        score += 1.5
            if score > best_score:
                best_score = score
                best_move = (r, c)
        return best_move
