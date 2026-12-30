"""Task 3: Game-HexGrid — 7x7 Hex adversarial board game."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

BOARD_SIZE = 7
HEX_DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))


def _connects_tb(b: np.ndarray) -> bool:
    """True iff stones == 1 connect row 0 to row N-1 on canonical board `b`."""
    n = b.shape[0]
    stack = [(0, c) for c in range(n) if b[0, c] == 1]
    seen = set(stack)
    while stack:
        r, c = stack.pop()
        if r == n - 1:
            return True
        for dr, dc in HEX_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and b[nr, nc] == 1 and (nr, nc) not in seen:
                seen.add((nr, nc))
                stack.append((nr, nc))
    return False


def check_winner(board: np.ndarray) -> int:
    if _connects_tb(board):
        return 1
    if _connects_tb(-board.T):
        return -1
    return 0


def shortest_path_distance(board: np.ndarray, player: int) -> float:
    """O(V) 0-1 BFS shortest empty-cell count needed for `player` to connect its edges."""
    b = board if player == 1 else -board.T
    n = b.shape[0]
    dist = np.full((n, n), 999, dtype=np.int32)
    dq: deque[tuple[int, int]] = deque()
    for c in range(n):
        if b[0, c] != -1:
            cost = 0 if b[0, c] == 1 else 1
            dist[0, c] = cost
            dq.appendleft((0, c)) if cost == 0 else dq.append((0, c))

    while dq:
        r, c = dq.popleft()
        d = int(dist[r, c])
        if r == n - 1:
            return float(d)
        for dr, dc in HEX_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and b[nr, nc] != -1:
                step = 0 if b[nr, nc] == 1 else 1
                nd = d + step
                if nd < dist[nr, nc]:
                    dist[nr, nc] = nd
                    dq.appendleft((nr, nc)) if step == 0 else dq.append((nr, nc))
    return 999.0


class _BuiltInOpponent:
    """Calibrated opponent: 'greedy' (1-ply ID) or 'tactical_strong' (2-ply OOD)."""

    def __init__(self, strength: str, seed: int):
        self.strength = strength
        self.rng = np.random.default_rng(seed)

    def select_move(self, board: np.ndarray, player: int) -> tuple[int, int]:
        n = board.shape[0]
        empties = list(zip(*np.where(board == 0)))
        if len(empties) == 1:
            return int(empties[0][0]), int(empties[0][1])

        if self.strength == "greedy":
            best_sc, best_mv = -1e9, (int(empties[0][0]), int(empties[0][1]))
            for r, c in empties:
                board[r, c] = player
                sc = (
                    shortest_path_distance(board, -player)
                    - shortest_path_distance(board, player)
                    - 0.06 * (abs(r - 3) + abs(c - 3))
                    + float(self.rng.normal(0.0, 0.18))
                )
                board[r, c] = 0
                if sc > best_sc:
                    best_sc, best_mv = sc, (int(r), int(c))
            return best_mv

        scored = []
        for r, c in empties:
            board[r, c] = player
            my_d = shortest_path_distance(board, player)
            if my_d == 0.0:
                board[r, c] = 0
                return int(r), int(c)
            op_d = shortest_path_distance(board, -player)
            board[r, c] = 0
            scored.append(((op_d - my_d) - 0.08 * (abs(r - 3) + abs(c - 3)), int(r), int(c)))
        scored.sort(key=lambda x: -x[0])

        best_val, best_mv = -1e9, (scored[0][1], scored[0][2])
        for _, r, c in scored[:8]:
            board[r, c] = player
            rem = list(zip(*np.where(board == 0)))
            replies = sorted(
                (
                    (
                        sum(
                            1 for dr, dc in HEX_DIRS
                            if 0 <= rr + dr < n and 0 <= cc + dc < n and board[rr + dr, cc + dc] != 0
                        ),
                        int(rr), int(cc),
                    )
                    for rr, cc in rem
                ),
                key=lambda x: -x[0],
            )[:12]
            worst = 1e9
            for _, rr, cc in replies:
                board[rr, cc] = -player
                val = shortest_path_distance(board, -player) - shortest_path_distance(board, player)
                board[rr, cc] = 0
                if val < worst:
                    worst = val
            board[r, c] = 0
            tot = worst + float(self.rng.normal(0.0, 0.05))
            if tot > best_val:
                best_val, best_mv = tot, (r, c)
        return best_mv


@register_task
class GameHexGridTask(BaseTask):
    name = "game_hexgrid"
    domain = "Adversarial Game & Search"
    policy_class = "HexPolicy"
    target_latency_ms = 5.0
    interface_hint = (
        "Define `class HexPolicy` with `select_move(self, board, player, step) -> tuple[int, int]`. "
        "7x7 int8 board (0=empty, 1=Top-Bottom, -1=Left-Right)."
    )
    kit = (
        "HeuristicKit [Adversarial Game & Search]:\n"
        "1. Canonicalize `-board.T` when `player == -1` (remember to transpose move `(c, r)` back!).\n"
        "2. Combine 0-1 BFS shortest-path pruning with bridge-aware electrical resistance + 2-ply minimax.\n"
        "3. Or compose `hex_canonicalize`, `hex_shortest_path`, `hex_resistance_score` from `nanoheuristic.primitives`."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = ["Use shortest-path / electrical resistance + bridge defense + 2-ply search on top-K moves."]
        if diag.get("illegal_moves", 0) > 0:
            hints.insert(0, "Illegal move detected! Always verify board[r, c] == 0.")
        if diag.get("win_rate_as_P2_LR", 0) < diag.get("win_rate_as_P1_TB", 0) - 15:
            hints.append("Asymmetric P1 vs P2 win rate: canonicalize `-board.T` for Player -1.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        n_games = 16 if split == "id" else 20
        strength = "greedy" if split == "id" else "tactical_strong"
        base_seed = 300 if split == "id" else 3000

        per_game: list[float] = []
        wins = {1: 0, -1: 0}
        games = {1: 0, -1: 0}
        illegal, total_moves, total_time = 0, 0, 0.0

        for g in range(n_games):
            rng = np.random.default_rng(base_seed + g)
            board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
            agent_p = 1 if (g % 2 == 0) else -1
            opp = _BuiltInOpponent(strength, base_seed + 100 + g)
            policy = policy_cls()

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

            turn, winner = 1, 0
            while winner == 0 and step < BOARD_SIZE * BOARD_SIZE:
                if turn == agent_p:
                    t0 = time.perf_counter()
                    try:
                        r, c = (int(v) for v in policy.select_move(board.copy(), agent_p, step))
                    except Exception as exc:
                        return TaskEvalResult(self.name, split, per_seed_scores=per_game, error=f"Runtime error: {exc}")
                    total_time += time.perf_counter() - t0
                    total_moves += 1
                    if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == 0):
                        illegal += 1
                        winner = -agent_p
                        break
                    board[r, c] = agent_p
                else:
                    r, c = opp.select_move(board.copy(), turn)
                    board[r, c] = turn
                winner = check_winner(board)
                turn, step = -turn, step + 1

            won = 100.0 if winner == agent_p else 0.0
            per_game.append(won)
            games[agent_p] += 1
            wins[agent_p] += int(won > 0)

        return TaskEvalResult(
            self.name,
            split,
            float(np.mean(per_game)),
            per_game,
            (total_time / max(total_moves, 1)) * 1000.0,
            {
                "win_rate_as_P1_TB": round(wins[1] / max(games[1], 1) * 100.0, 1),
                "win_rate_as_P2_LR": round(wins[-1] / max(games[-1], 1) * 100.0, 1),
                "illegal_moves": illegal,
                "opponent": strength,
                "total_games": n_games,
            },
        )
