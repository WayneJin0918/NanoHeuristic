"""Oracle Heuristic: Monotonic Exponential Snake Gradient + Smoothness + 2-Ply Chance Expectimax for game_2048."""

from __future__ import annotations

import numpy as np

from nanoheuristic.tasks.ctrl_game import step_2048_board

_SNAKE_EXP = (2.15 ** np.array([
    [15, 14, 13, 12],
    [8,  9, 10, 11],
    [7,  6,  5,  4],
    [0,  1,  2,  3],
], dtype=np.float64))


def _board_value(b: np.ndarray) -> float:
    lg = np.where(b > 0, np.log2(np.maximum(b, 1)), 0.0)
    snake_sc = float((_SNAKE_EXP * (b.astype(np.float64) ** 0.92)).sum())
    emp = float((b == 0).sum())
    # Smoothness & merge readiness along rows and cols
    dh = np.abs(lg[:, :-1] - lg[:, 1:])
    dv = np.abs(lg[:-1, :] - lg[1:, :])
    eq_bonus = float(((lg[:, :-1] == lg[:, 1:]) & (b[:, :-1] > 0)).sum() + ((lg[:-1, :] == lg[1:, :]) & (b[:-1, :] > 0)).sum())
    # Monotonicity: row 0 decreasing left->right, row 1 increasing left->right, col 0 decreasing top->bottom
    mono_pen = (
        float(np.maximum(0.0, lg[0, 1:] - lg[0, :-1]).sum()) * 320.0
        + float(np.maximum(0.0, lg[1:, 0] - lg[:-1, 0]).sum()) * 220.0
    )
    corner_lock = 900.0 if int(b[0, 0]) == int(b.max()) else -1400.0
    return snake_sc * 0.06 + emp * 340.0 + eq_bonus * 190.0 - float(dh.sum() + dv.sum()) * 75.0 - mono_pen + corner_lock


def _best_reply_val(b: np.ndarray) -> float:
    best = -1e12
    for a in range(4):
        nb, g, mv = step_2048_board(b, a)
        if mv:
            v = _board_value(nb) + 1.8 * g
            if v > best:
                best = v
    return best if best > -1e11 else (_board_value(b) - 8000.0)


class Game2048Policy:
    def select_action(self, board: np.ndarray, step: int) -> int:
        cands = []
        for a in range(4):
            nb, g, mv = step_2048_board(board, a)
            if mv:
                cands.append((_board_value(nb) + 1.8 * g, a, nb, g))
        if not cands:
            return 0
        if len(cands) == 1:
            return cands[0][1]

        cands.sort(key=lambda x: -x[0])
        best_a, best_ev = cands[0][1], -1e18
        for _, a, nb, g in cands[:3]:
            emp = list(zip(*np.where(nb == 0)))
            if not emp:
                ev = _board_value(nb) + 1.8 * g
            else:
                # Sample up to 5 most critical empty cells (prioritizing top-left corner risk!)
                emp_sorted = sorted(emp, key=lambda rc: rc[0] + rc[1])[:5]
                acc, w_tot = 0.0, 0.0
                for r, c in emp_sorted:
                    w_cell = 1.4 if (r + c <= 2) else 1.0
                    nb[r, c] = 2
                    v2 = _best_reply_val(nb)
                    nb[r, c] = 4
                    v4 = _best_reply_val(nb)
                    nb[r, c] = 0
                    acc += w_cell * (0.78 * v2 + 0.22 * v4)
                    w_tot += w_cell
                ev = 1.8 * g + acc / w_tot
            if ev > best_ev:
                best_ev, best_a = ev, a
        return best_a
