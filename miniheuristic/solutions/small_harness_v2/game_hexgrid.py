"""Small-Model Harness v2 (Verified Primitives + AutoTuner) for Game-HexGrid."""

from __future__ import annotations

import numpy as np

from miniheuristic.opt.primitives import (
    hex_canonicalize,
    hex_resistance_score,
    hex_shortest_path,
)

PARAMS = {
    "top_k": 9,
    "bridge_cond": 0.65,
    "center_w": 0.05
}


class HexPolicy:
    def select_move(self, board: np.ndarray, player: int, step: int) -> tuple[int, int]:
        cb = hex_canonicalize(board, player)
        n = cb.shape[0]
        empties = list(zip(*np.where(cb == 0)))
        if len(empties) == 1:
            r, c = int(empties[0][0]), int(empties[0][1])
            return (r, c) if player == 1 else (c, r)

        # Fast 1-ply shortest-path pre-ranking
        cands = []
        for r, c in empties:
            cb[r, c] = 1
            my_d = hex_shortest_path(cb, 1)
            if my_d == 0.0:
                return (int(r), int(c)) if player == 1 else (int(c), int(r))
            op_d = hex_shortest_path(cb, -1)
            cb[r, c] = 0
            cen = -PARAMS["center_w"] * (abs(r - 3) + abs(c - 3))
            cands.append(((op_d - my_d) + cen, int(r), int(c)))

        cands.sort(key=lambda x: -x[0])
        k = max(2, int(PARAMS["top_k"]))
        best_val = -1e9
        best_mv = (cands[0][1], cands[0][2])
        for _, r, c in cands[:k]:
            cb[r, c] = 1
            val = hex_resistance_score(cb, bridge_cond=float(PARAMS["bridge_cond"]))
            cb[r, c] = 0
            if val > best_val:
                best_val = val
                best_mv = (r, c)

        r, c = best_mv
        return (r, c) if player == 1 else (c, r)
