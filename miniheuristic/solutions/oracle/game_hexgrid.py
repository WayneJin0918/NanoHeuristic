import math
from collections import deque

import numpy as np

PARAMS = {"top_k": 6, "opp_k": 5, "w_res": 3.8, "w_dist": 1.6, "w_bridge": 2.2, "w_center": 0.16, "g_bridge": 0.70, "r_stone": 0.02}
N = 7
NEI = [[(r + dr) * N + c + dc for dr, dc in ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)) if 0 <= r + dr < N and 0 <= c + dc < N] for r in range(N) for c in range(N)]
ADJ = np.array([[1.0 if v in NEI[u] else 0.0 for v in range(49)] for u in range(49)], dtype=np.float64)
CW = np.array([1.0 - 0.14 * (abs(i // N - 3) + abs(i % N - 3)) for i in range(49)])
_br = [(r * N + c, (r + dr) * N + c + dc, (r + a) * N + c + b, (r + x) * N + c + y) for r in range(N) for c in range(N) for dr, dc, a, b, x, y in ((-1, 2, -1, 1, 0, 1), (-2, 1, -1, 0, -1, 1), (-1, -1, -1, 0, 0, -1)) if 0 <= r + dr < N and 0 <= c + dc < N]
BR_U, BR_V, BR_C1, BR_C2 = (np.array(z, dtype=np.int64) for z in zip(*_br))
EBR = (
    np.array([(N + c, c, c + 1, 1) for c in range(N - 1)] + [(35 + c, 42 + c - 1, 42 + c, 0) for c in range(1, N)], dtype=np.int64),
    np.array([(r * N + 1, r * N, (r + 1) * N, 1) for r in range(N - 1)] + [(r * N + 5, (r - 1) * N + 6, r * N + 6, 0) for r in range(1, N)], dtype=np.int64),
)
SRC, SNK, DIAG = (np.arange(49) < N, np.arange(49) % N == 0), (np.arange(49) >= 42, np.arange(49) % N == 6), np.diag_indices(49)


def _dist(flat: np.ndarray, who: int, tb: bool) -> int:
    dist, q = [99] * 49, deque()
    for u in (range(N) if tb else range(0, 49, N)):
        if flat[u] != -who:
            dist[u] = 0 if flat[u] == who else 1
            (q.appendleft if flat[u] == who else q.append)(u)
    while q:
        u = q.popleft()
        if (u >= 42) if tb else (u % N == 6):
            return dist[u]
        du = dist[u]
        for nb in NEI[u]:
            v = flat[nb]
            if v != -who and (du if v == who else du + 1) < dist[nb]:
                dist[nb] = du if v == who else du + 1
                (q.appendleft if v == who else q.append)(nb)
    return 99


def _res(flat: np.ndarray, who: int, tb: bool, need_imp: bool = False):
    p, active, side = PARAMS, flat != -who, 0 if tb else 1
    res, af, gb = np.where(flat == who, p["r_stone"], 1.0), (flat != -who).astype(np.float64), p["g_bridge"]
    G = (ADJ / (res[:, None] + res[None, :])) * (af[:, None] * af[None, :])
    bm = (flat[BR_U] == who) & (flat[BR_V] == who) & (flat[BR_C1] == 0) & (flat[BR_C2] == 0)
    if np.any(bm):
        G[BR_U[bm], BR_V[bm]] += gb
        G[BR_V[bm], BR_U[bm]] += gb
    g_src, g_snk, ebr = np.where(SRC[side] & active, 1.0 / res, 0.0), np.where(SNK[side] & active, 1.0 / res, 0.0), EBR[side]
    em = (flat[ebr[:, 0]] == who) & (flat[ebr[:, 1]] == 0) & (flat[ebr[:, 2]] == 0)
    if np.any(em):
        np.add.at(g_src, ebr[em & (ebr[:, 3] == 1), 0], gb)
        np.add.at(g_snk, ebr[em & (ebr[:, 3] == 0), 0], gb)
    L = -G
    L[DIAG] = G.sum(1) + g_src + g_snk + np.where(active, 1e-6, 1.0)
    V = np.linalg.solve(L, g_src)
    cond = float(np.dot(g_snk, V))
    if cond <= 1e-9:
        return (1e6, np.zeros(49)) if need_imp else 1e6
    if not need_imp:
        return 1.0 / cond
    dv = V[:, None] - V[None, :]
    return 1.0 / cond, np.where(flat == 0, 0.5 * np.sum(G * dv * dv, 1) + g_src * (1.0 - V) ** 2 + g_snk * V * V, 0.0)


def _bridge_bonus(flat: np.ndarray, focus: int = -1) -> np.ndarray:
    bon = np.zeros(49, dtype=np.float64)
    fu, fv, f1, f2 = flat[BR_U], flat[BR_V], flat[BR_C1], flat[BR_C2]
    same, w = (fu != 0) & (fu == fv), np.where(fu == 1, 2.4, 2.0)
    np.add.at(bon, BR_C2[same & (f1 == -fu) & (f2 == 0)], w[same & (f1 == -fu) & (f2 == 0)])
    np.add.at(bon, BR_C1[same & (f2 == -fu) & (f1 == 0)], w[same & (f2 == -fu) & (f1 == 0)])
    for ebr, who, ew in ((EBR[0], 1, 2.6), (EBR[1], -1, 2.2)):
        eu, e1, e2 = flat[ebr[:, 0]] == who, flat[ebr[:, 1]], flat[ebr[:, 2]]
        np.add.at(bon, ebr[eu & (e1 == -who) & (e2 == 0), 2], ew)
        np.add.at(bon, ebr[eu & (e2 == -who) & (e1 == 0), 1], ew)
    if focus >= 0:
        bon[NEI[focus]] += 0.35 * (flat[NEI[focus]] == 0)
    return bon


class HexPolicy:
    def _eval(self, flat: np.ndarray) -> float:
        dm, do = _dist(flat, 1, True), _dist(flat, -1, False)
        if dm == 0 or do == 0:
            return 1000.0 if dm == 0 else -1000.0
        return PARAMS["w_res"] * math.log((_res(flat, -1, False) + 1e-4) / (_res(flat, 1, True) + 1e-4)) + PARAMS["w_dist"] * (do - dm)

    def select_move(self, board: np.ndarray, player: int, step: int) -> tuple[int, int]:
        flat = (board.copy() if player == 1 else (-board.T).copy()).ravel()
        empties = np.flatnonzero(flat == 0)
        if len(empties) == 49:
            return (3, 3)
        ret = lambda u: divmod(int(u), N) if player == 1 else (int(u) % N, int(u) // N)
        for u in empties:
            flat[u] = 1
            if _dist(flat, 1, True) == 0:
                return ret(u)
            flat[u] = 0
        pool = empties
        if _dist(flat, -1, False) == 1:
            saves = []
            for u in empties:
                flat[u] = 1
                if _dist(flat, -1, False) > 1:
                    saves.append(int(u))
                flat[u] = 0
            if saves:
                if len(saves) == 1:
                    return ret(saves[0])
                pool = np.array(saves, dtype=np.int64)
        _, im0 = _res(flat, 1, True, True)
        _, io0 = _res(flat, -1, False, True)
        base = im0 / (im0.max() + 1e-9) + io0 / (io0.max() + 1e-9) + PARAMS["w_center"] * CW
        cands = pool[np.argsort(-(base + PARAMS["w_bridge"] * _bridge_bonus(flat))[pool])[: int(PARAMS["top_k"])]].tolist()
        best_u, best_val, alpha = cands[0], -1e9, -1e9
        for u in cands:
            flat[u], rem = 1, empties[empties != u]
            if _dist(flat, -1, False) == 1:
                val = -900.0
            elif len(rem) == 0:
                val = self._eval(flat)
            else:
                sco, val = base + PARAMS["w_bridge"] * _bridge_bonus(flat, u), 1e9
                for v in rem[np.argsort(-sco[rem])[: int(PARAMS["opp_k"])]]:
                    flat[v] = -1
                    val = min(val, self._eval(flat))
                    flat[v] = 0
                    if val <= alpha:
                        break
            flat[u] = 0
            if val > best_val:
                best_val, best_u, alpha = val, u, max(alpha, val)
        return ret(best_u)
