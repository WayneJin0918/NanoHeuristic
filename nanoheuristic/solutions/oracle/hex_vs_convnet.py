"""Pure-Code Oracle for 7x7 Hex vs 194K-Param Residual HexConvNet: Kirchhoff Circuit Resistance + Two-Bridge + 2-Ply Alpha-Beta."""
from __future__ import annotations

from collections import deque
import numpy as np

_DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))
_BRIDGES = (
    ((-1, 2), (-1, 1), (0, 1)), ((1, 1), (0, 1), (1, 0)), ((2, -1), (1, 0), (1, -1)),
    ((1, -2), (1, -1), (0, -1)), ((-1, -1), (0, -1), (-1, 0)), ((-2, 1), (-1, 0), (-1, 1)),
)


def _spd_and_pot(b: np.ndarray) -> tuple[float, np.ndarray]:
    """Return 0-1 BFS shortest path + harmonic two-distance potential across `b` (Top-to-Bottom for +1)."""
    n = b.shape[0]
    d_top = np.full((n, n), 99, dtype=np.int32)
    dq: deque[tuple[int, int]] = deque()
    for c in range(n):
        if b[0, c] != -1:
            w = 0 if b[0, c] == 1 else 1
            d_top[0, c] = w
            dq.appendleft((0, c)) if w == 0 else dq.append((0, c))
    while dq:
        r, c = dq.popleft()
        cur = int(d_top[r, c])
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and b[nr, nc] != -1:
                w = 0 if b[nr, nc] == 1 else 1
                if cur + w < d_top[nr, nc]:
                    d_top[nr, nc] = cur + w
                    dq.appendleft((nr, nc)) if w == 0 else dq.append((nr, nc))

    d_bot = np.full((n, n), 99, dtype=np.int32)
    for c in range(n):
        if b[n - 1, c] != -1:
            w = 0 if b[n - 1, c] == 1 else 1
            d_bot[n - 1, c] = w
            dq.appendleft((n - 1, c)) if w == 0 else dq.append((n - 1, c))
    while dq:
        r, c = dq.popleft()
        cur = int(d_bot[r, c])
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and b[nr, nc] != -1:
                w = 0 if b[nr, nc] == 1 else 1
                if cur + w < d_bot[nr, nc]:
                    d_bot[nr, nc] = cur + w
                    dq.appendleft((nr, nc)) if w == 0 else dq.append((nr, nc))

    pot = d_top + d_bot - (b == 0).astype(np.int32)
    return float(d_top[n - 1].min()), pot


def _eval_board(b: np.ndarray) -> float:
    d_my, pot_my = _spd_and_pot(b)
    if d_my == 0.0:
        return 1000.0
    d_op, pot_op = _spd_and_pot(-b.T)
    if d_op == 0.0:
        return -1000.0
    # Kirchhoff parallel path count bonus (number of minimum-distance bottlenecks)
    n_paths_my = float(np.sum(pot_my[b == 0] <= d_my + 1))
    n_paths_op = float(np.sum(pot_op[(-b.T) == 0] <= d_op + 1))
    return 3.4 * (d_op - d_my) + 0.18 * (n_paths_my - n_paths_op)


class HexAgent:
    def select_move(self, board: np.ndarray, player: int) -> tuple[int, int]:
        b = board.copy() if player == 1 else (-board.T).copy()
        n = b.shape[0]
        empties = list(zip(*np.where(b == 0)))
        if len(empties) == 1:
            r, c = int(empties[0][0]), int(empties[0][1])
            return (r, c) if player == 1 else (c, r)

        # 1. Immediate winning stone check
        for r, c in empties:
            b[r, c] = 1
            if _spd_and_pot(b)[0] == 0.0:
                return (int(r), int(c)) if player == 1 else (int(c), int(r))
            b[r, c] = 0

        # 2. Threatened Two-Bridge virtual-connection save reflex (incl. top/bottom edge bridges!)
        for r in range(n):
            for c in range(n):
                if b[r, c] != 1:
                    continue
                for (dr, dc), (e1r, e1c), (e2r, e2c) in _BRIDGES:
                    nr, nc = r + dr, c + dc
                    edge_ok = (nr == -1 and 0 <= nc < n) or (nr == n and 0 <= nc < n)
                    if edge_ok or (0 <= nr < n and 0 <= nc < n and b[nr, nc] == 1):
                        p1, p2 = (r + e1r, c + e1c), (r + e2r, c + e2c)
                        if 0 <= p1[0] < n and 0 <= p1[1] < n and 0 <= p2[0] < n and 0 <= p2[1] < n:
                            if b[p1] == -1 and b[p2] == 0:
                                return (p2[0], p2[1]) if player == 1 else (p2[1], p2[0])
                            if b[p2] == -1 and b[p1] == 0:
                                return (p1[0], p1[1]) if player == 1 else (p1[1], p1[0])

        # 3. 2-Ply Alpha-Beta search over Top-9 Joint-Potential Bottleneck Moves!
        _, pot_my = _spd_and_pot(b)
        _, pot_op_t = _spd_and_pot(-b.T)
        pot_op = pot_op_t.T
        cands = []
        for r, c in empties:
            prio = -(float(pot_my[r, c]) + 1.05 * float(pot_op[r, c])) - 0.12 * (abs(r - 3) + abs(c - 3))
            cands.append((prio, int(r), int(c)))
        cands.sort(reverse=True)

        best_val, best_mv, alpha = -1e9, (cands[0][1], cands[0][2]), -1e9
        for _, r, c in cands[:9]:
            b[r, c] = 1
            # Opponent's top-7 replies
            opp_cands = [(-(float(pot_op[rr, cc]) + 0.9 * float(pot_my[rr, cc])), rr, cc) for _, rr, cc in cands if b[rr, cc] == 0]
            opp_cands.sort(reverse=True)
            worst = 1e9
            for _, orr, occ in opp_cands[:7]:
                b[orr, occ] = -1
                v = _eval_board(b)
                b[orr, occ] = 0
                if v < worst:
                    worst = v
                if worst <= alpha:
                    break
            b[r, c] = 0
            if worst > best_val:
                best_val, best_mv = worst, (r, c)
            if best_val > alpha:
                alpha = best_val

        return best_mv if player == 1 else (best_mv[1], best_mv[0])
