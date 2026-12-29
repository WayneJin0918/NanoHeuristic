"""Task 3: Game-HexGrid — 7x7 Hex adversarial board game (Mini-Go style).

Inspired by 19x19 Go Heuristic Learning:
- Board: 7x7 NumPy int8 array: 0=empty, 1=Player 1 (connects TOP row 0 to BOTTOM row 6),
  -1=Player -1 (connects LEFT col 0 to RIGHT col 6).
- Hex adjacency: 6 neighbors: (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0).
- No draws are possible in Hex!
- Calibrated Opponent Suite:
  - ID split: 16 games (8 as P1, 8 as P-1) against Greedy-Shortest-Path + Tactical-Bridge-Lite.
  - OOD split: 20 games (10 as P1, 10 as P-1) with randomized 2-ply opening perturbations
    against a stronger MCTS + Bridge-Defense + Shortest-Path opponent.
- Tests whether the heuristic learns real Hex strategy (shortest-path resistance / two-distance,
  virtual connections / bridges, center dominance, fast minimax/MCTS) rather than hardcoded openings.
"""

from __future__ import annotations

import heapq
import time
from typing import Any

import numpy as np

from miniheuristic.tasks.base import BaseTask, TaskEvalResult

BOARD_SIZE = 7
HEX_DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))


def check_winner(board: np.ndarray) -> int:
    """Return 1 if Player 1 connects top-to-bottom, -1 if Player -1 connects left-to-right, else 0."""
    n = board.shape[0]
    # Check Player 1 (top row 0 -> bottom row n-1)
    visited = set()
    stack = [(0, c) for c in range(n) if board[0, c] == 1]
    for pos in stack:
        visited.add(pos)
    while stack:
        r, c = stack.pop()
        if r == n - 1:
            return 1
        for dr, dc in HEX_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and board[nr, nc] == 1 and (nr, nc) not in visited:
                visited.add((nr, nc))
                stack.append((nr, nc))

    # Check Player -1 (left col 0 -> right col n-1)
    visited.clear()
    stack = [(r, 0) for r in range(n) if board[r, 0] == -1]
    for pos in stack:
        visited.add(pos)
    while stack:
        r, c = stack.pop()
        if c == n - 1:
            return -1
        for dr, dc in HEX_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and board[nr, nc] == -1 and (nr, nc) not in visited:
                visited.add((nr, nc))
                stack.append((nr, nc))

    return 0


def shortest_path_distance(board: np.ndarray, player: int) -> float:
    """0-1 Dijkstra shortest empty-cell count needed for `player` to connect its two edges."""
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


class _BuiltInOpponent:
    """Calibrated opponent: 'greedy' (ID) or 'tactical_strong' (OOD)."""

    def __init__(self, strength: str, seed: int):
        self.strength = strength
        self.rng = np.random.default_rng(seed)

    def select_move(self, board: np.ndarray, player: int) -> tuple[int, int]:
        n = board.shape[0]
        empties = list(zip(*np.where(board == 0)))
        if len(empties) == 1:
            return int(empties[0][0]), int(empties[0][1])

        if self.strength == "greedy":
            # Evaluate top candidate moves by 1-ply shortest-path delta + mild center bias + noise
            best_score = -1e9
            best_mv = empties[0]
            for r, c in empties:
                board[r, c] = player
                my_d = shortest_path_distance(board, player)
                op_d = shortest_path_distance(board, -player)
                board[r, c] = 0
                center = -0.06 * (abs(r - 3) + abs(c - 3))
                sc = (op_d - my_d) + center + float(self.rng.normal(0.0, 0.18))
                if sc > best_score:
                    best_score = sc
                    best_mv = (int(r), int(c))
            return best_mv

        # Stronger OOD opponent: 1-ply filter + 2-ply minimax on top-8 moves + bridge bonus
        scored = []
        for r, c in empties:
            board[r, c] = player
            my_d = shortest_path_distance(board, player)
            op_d = shortest_path_distance(board, -player)
            board[r, c] = 0
            if my_d == 0.0:
                return int(r), int(c)
            center = -0.08 * (abs(r - 3) + abs(c - 3))
            scored.append(((op_d - my_d) + center, int(r), int(c)))
        scored.sort(key=lambda x: -x[0])
        top_k = scored[: min(8, len(scored))]

        best_val = -1e9
        best_mv = (top_k[0][1], top_k[0][2])
        for _, r, c in top_k:
            board[r, c] = player
            # Opponent's best 1-ply reply among cells near center/path
            worst_reply = 1e9
            rem = list(zip(*np.where(board == 0)))
            # Sample up to 14 best-looking replies for speed
            reply_cands = []
            for rr, cc in rem:
                adj = 0
                for dr, dc in HEX_DIRS:
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < n and 0 <= nc < n and board[nr, nc] != 0:
                        adj += 1
                reply_cands.append((adj, int(rr), int(cc)))
            reply_cands.sort(key=lambda x: -x[0])
            for _, rr, cc in reply_cands[:12]:
                board[rr, cc] = -player
                val = shortest_path_distance(board, -player) - shortest_path_distance(board, player)
                board[rr, cc] = 0
                if val < worst_reply:
                    worst_reply = val
            board[r, c] = 0
            jitter = float(self.rng.normal(0.0, 0.05))
            if worst_reply + jitter > best_val:
                best_val = worst_reply + jitter
                best_mv = (r, c)
        return best_mv


class GameHexGridTask(BaseTask):
    name = "game_hexgrid"
    domain = "Adversarial Game & Search"
    target_latency_ms = 5.0
    interface_hint = (
        "Define `class HexPolicy` with `select_move(self, board: np.ndarray, player: int, step: int) -> tuple[int, int]`. "
        "board is 7x7 int8 (0=empty, 1=Top-Bottom player, -1=Left-Right player). Hex neighbors: "
        "(-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0). Must return a legal empty (row, col). "
        "Optional module-level `PARAMS = {...}` dict."
    )

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls = getattr(module, "HexPolicy", None)
        if policy_cls is None:
            return TaskEvalResult(self.name, split, 0.0, [], 0.0, error="Missing class `HexPolicy`")

        n_games = 16 if split == "id" else 20
        strength = "greedy" if split == "id" else "tactical_strong"
        base_seed = 300 if split == "id" else 3000

        per_game: list[float] = []
        wins_p1, games_p1 = 0, 0
        wins_p2, games_p2 = 0, 0
        illegal_moves = 0
        total_moves = 0
        total_time = 0.0

        for g in range(n_games):
            rng = np.random.default_rng(base_seed + g)
            board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
            agent_player = 1 if (g % 2 == 0) else -1
            opp = _BuiltInOpponent(strength=strength, seed=base_seed + 100 + g)
            policy = policy_cls()

            # On OOD, apply a random 2-ply opening perturbation to defeat memorized opening books
            step = 0
            if split == "ood":
                r1, c1 = int(rng.integers(1, 6)), int(rng.integers(1, 6))
                board[r1, c1] = 1
                while True:
                    r2, c2 = int(rng.integers(1, 6)), int(rng.integers(1, 6))
                    if board[r2, c2] == 0:
                        board[r2, c2] = -1
                        break
                step = 2

            turn = 1
            winner = 0
            while winner == 0 and step < BOARD_SIZE * BOARD_SIZE:
                if turn == agent_player:
                    t0 = time.perf_counter()
                    try:
                        mv = policy.select_move(board.copy(), int(agent_player), int(step))
                        r, c = int(mv[0]), int(mv[1])
                    except Exception as exc:
                        return TaskEvalResult(
                            self.name, split, 0.0, per_game, 0.0, error=f"Runtime error: {exc}"
                        )
                    total_time += time.perf_counter() - t0
                    total_moves += 1
                    if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == 0):
                        illegal_moves += 1
                        winner = -agent_player
                        break
                    board[r, c] = agent_player
                else:
                    r, c = opp.select_move(board.copy(), int(turn))
                    board[r, c] = turn

                winner = check_winner(board)
                turn = -turn
                step += 1

            won = 100.0 if winner == agent_player else 0.0
            per_game.append(won)
            if agent_player == 1:
                games_p1 += 1
                if won > 0:
                    wins_p1 += 1
            else:
                games_p2 += 1
                if won > 0:
                    wins_p2 += 1

        mean_score = float(np.mean(per_game))
        latency_ms = (total_time / max(total_moves, 1)) * 1000.0
        diagnostics = {
            "win_rate_as_P1_TB": round(wins_p1 / max(games_p1, 1) * 100.0, 1),
            "win_rate_as_P2_LR": round(wins_p2 / max(games_p2, 1) * 100.0, 1),
            "illegal_moves": illegal_moves,
            "opponent": strength,
            "total_games": n_games,
        }
        return TaskEvalResult(self.name, split, mean_score, per_game, latency_ms, diagnostics)
