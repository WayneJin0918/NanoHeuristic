"""Defensive and Offensive HexPolicy using Shortest-Path Delta."""

from __future__ import annotations

import heapq

import numpy as np

PARAMS = {
    "self_weight": 1.0,
    "opp_weight": 2.0,
}

HEX_DIRS = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]

def shortest_path_distance(board: np.ndarray, player: int) -> float:
    n = board.shape[0]
    INF = 999.0
    dist = np.full((n, n), INF, dtype=np.float64)
    pq: list[tuple[float, int, int]] = []

    if player == 1:
        for c in range(n):
            v = board[0, c]
            if v == -1:
                continue
            cost = 0.0 if v == 1 else 1.0
            dist[0, c] = cost
            heapq.heappush(pq, (cost, 0, c))
    else:
        for r in range(n):
            v = board[r, 0]
            if v == 1:
                continue
            cost = 0.0 if v == -1 else 1.0
            dist[r, 0] = cost
            heapq.heappush(pq, (cost, r, 0))

    while pq:
        d, r, c = heapq.heappop(pq)
        if d > dist[r, c]:
            continue
        if (player == 1 and r == n - 1) or (player == -1 and c == n - 1):
            return d
        for dr, dc in HEX_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n:
                v = board[nr, nc]
                if v == -player:
                    continue
                nd = d + (0.0 if v == player else 1.0)
                if nd < dist[nr, nc]:
                    dist[nr, nc] = nd
                    heapq.heappush(pq, (nd, nr, nc))
    return INF

class HexPolicy:
    def select_move(self, board: np.ndarray, player: int, step: int) -> tuple[int, int]:
        n = board.shape[0]
        empty_cells = [(r, c) for r in range(n) for c in range(n) if board[r, c] == 0]
        if not empty_cells:
            return (0, 0)

        # Opening move
        mid = n // 2
        if step == 0 and board[mid, mid] == 0:
            return (mid, mid)

        best_cell = empty_cells[0]
        best_score = -99999.0

        base_self = shortest_path_distance(board, player)
        base_opp = shortest_path_distance(board, -player)

        for r, c in empty_cells:
            board[r, c] = player
            new_self = shortest_path_distance(board, player)
            board[r, c] = 0

            board[r, c] = -player
            new_opp = shortest_path_distance(board, -player)
            board[r, c] = 0

            self_gain = base_self - new_self
            opp_gain = base_opp - new_opp

            score = PARAMS["self_weight"] * self_gain + PARAMS["opp_weight"] * opp_gain
            if new_self == 0.0:
                score += 1000.0

            if score > best_score:
                best_score = score
                best_cell = (r, c)

        return best_cell
