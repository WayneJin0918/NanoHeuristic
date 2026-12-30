"""Small+Harness (920 B): Two-Bridge Defense + Shortest-Path Potential vs 194K-Param HexConvNet."""
import numpy as np
from nanoheuristic.primitives import HEX_BRIDGES, hex_canonicalize, hex_shortest_path

PARAMS = {"w_opp": 1.15, "w_center": 0.14}


class HexAgent:
    def select_move(self, board, player):
        b = hex_canonicalize(board, player)
        n = b.shape[0]
        # 1. Immediate Two-Bridge virtual-connection defense reflex!
        for r in range(n):
            for c in range(n):
                if b[r, c] != 1:
                    continue
                for (dr, dc), (e1r, e1c), (e2r, e2c) in HEX_BRIDGES:
                    nr, nc = r + dr, c + dc
                    in_goal = (nr == -1 and 0 <= nc < n) or (nr == n and 0 <= nc < n)
                    if in_goal or (0 <= nr < n and 0 <= nc < n and b[nr, nc] == 1):
                        p1, p2 = (r + e1r, c + e1c), (r + e2r, c + e2c)
                        if 0 <= p1[0] < n and 0 <= p1[1] < n and 0 <= p2[0] < n and 0 <= p2[1] < n:
                            if b[p1] == -1 and b[p2] == 0:
                                return (p2[0], p2[1]) if player == 1 else (p2[1], p2[0])
                            if b[p2] == -1 and b[p1] == 0:
                                return (p1[0], p1[1]) if player == 1 else (p1[1], p1[0])

        best_sc, best_mv = -1e9, (0, 0)
        for r, c in zip(*np.where(b == 0)):
            b[r, c] = 1
            d_my = hex_shortest_path(b, 1)
            if d_my == 0.0:
                return (int(r), int(c)) if player == 1 else (int(c), int(r))
            d_op = hex_shortest_path(b, -1)
            b[r, c] = 0
            sc = PARAMS["w_opp"] * d_op - d_my - PARAMS["w_center"] * (abs(r - 3) + abs(c - 3))
            if sc > best_sc:
                best_sc, best_mv = sc, (int(r), int(c))
        return best_mv if player == 1 else (best_mv[1], best_mv[0])
