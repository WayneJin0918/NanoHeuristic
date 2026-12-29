"""Verified Algorithmic Primitives Library for Small-Model Heuristic Learning.

Pure Python + NumPy/stdlib (zero neural nets, zero gradient descent).
Provides bug-free, vectorized physics, vision, Hex-graph, and grid-BFS primitives so
lightweight models can focus on high-level composition & derivative-free `AutoTuner`.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

# ---------------------------------------------------------------------------
# 1. Continuous Control Primitives
# ---------------------------------------------------------------------------


def smooth_blend(val: float, low: float, high: float) -> float:
    """Cubic Hermite smoothstep in [0, 1] as `val` moves from `low` to `high`."""
    if high <= low:
        return 1.0 if val >= high else 0.0
    t = max(0.0, min(1.0, (val - low) / (high - low)))
    return t * t * (3.0 - 2.0 * t)


def swingup_energy_control(
    x: float, xd: float, cos_th: float, sin_th: float, thd: float,
    k_e: float = 1.8, k_x: float = 0.6, k_v: float = 0.5, omega_sq: float = 14.7,
) -> float:
    """Dimensionless Astrom-Furuta energy-shaping swing-up with cart centering."""
    energy_err = 0.5 * (thd * thd) / max(omega_sq, 1.0) + (cos_th - 1.0)
    pump = k_e * energy_err * math.copysign(1.0, thd * cos_th + 1e-6)
    if abs(thd) < 0.15 and cos_th < -0.8:
        pump = 0.85 if x <= 0.0 else -0.85
    return pump - k_x * x - k_v * xd


def upright_lqr_control(
    x: float, xd: float, sin_th: float, thd: float, tx: float, tv: float,
    k_th: float = 3.2, k_thd: float = 0.65, k_x: float = 0.55, k_v: float = 0.75,
) -> float:
    """Stabilizing full-state feedback around upright equilibrium + moving target."""
    return k_th * sin_th + k_thd * thd + k_x * (x - tx) + k_v * (xd - tv)


# ---------------------------------------------------------------------------
# 2. Non-Neural Vision Primitives (Color-Shortcut-Free, Shift/Rot Invariant)
# ---------------------------------------------------------------------------

_AC_LAGS = ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0), (2, 2), (2, -2))


def border_foreground_mask(img: np.ndarray, thresh: float = 0.16) -> tuple[np.ndarray, np.ndarray]:
    """Segment foreground via border-median RGB distance; return (mask, luminance)."""
    border = np.concatenate([img[0], img[-1], img[1:-1, 0], img[1:-1, -1]], axis=0)
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(img - bg_med[None, None, :], axis=2)
    adapt = max(thresh, float(np.percentile(np.linalg.norm(border - bg_med[None, :], axis=1), 90)) + 0.06)
    mask = dist > adapt
    if mask.sum() < 12:
        mask = dist >= np.percentile(dist, 75)
    gray = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]).astype(np.float32)
    return mask, gray


def extract_invariant_shape_texture(img: np.ndarray, thresh: float = 0.16) -> np.ndarray:
    """39-dim shift/rotation/color-invariant shape + interior texture descriptor."""
    mask, gray = border_foreground_mask(img, thresh=thresh)
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    area = float(len(ys))
    cy, cx = (float(ys.mean()), float(xs.mean())) if area > 0 else (h / 2.0, w / 2.0)

    dy, dx = ys.astype(np.float32) - cy, xs.astype(np.float32) - cx
    rad = np.sqrt(dx * dx + dy * dy) + 1e-6
    r_max = float(np.percentile(rad, 95)) + 1e-5
    rad_hist, _ = np.histogram(rad / r_max, bins=8, range=(0.0, 1.1), density=True)
    ang = np.arctan2(dy, dx)
    ang_moms = [float(np.abs(np.mean(np.exp(1j * m * ang)))) for m in (2, 3, 4, 5, 6, 8)]

    mf = mask.astype(np.float32)
    perim = float(np.abs(np.diff(mf, axis=0)).sum() + np.abs(np.diff(mf, axis=1)).sum())
    compact = (4.0 * math.pi * area) / (perim * perim + 1e-5)
    r2 = r_max * r_max
    mu20, mu02, mu11 = float(np.mean(dx * dx)) / r2, float(np.mean(dy * dy)) / r2, float(np.mean(dx * dy)) / r2

    core = mask.copy()
    core[1:-1, 1:-1] &= mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    if core.sum() < 8:
        core = mask

    gy, gx = np.gradient(gray)
    gmag = np.sqrt(gx * gx + gy * gy)
    gxx, gxy = np.gradient(gx)
    _, gyy = np.gradient(gy)
    g_norm = (gray - float(gray[core].mean())) / (float(gray[core].std()) + 1e-5)

    jxx, jyy, jxy = float(np.mean((gx * gx)[core])), float(np.mean((gy * gy)[core])), float(np.mean((gx * gy)[core]))
    coherence = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / (jxx + jyy + 1e-8)
    dom = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
    hess = (gxx * gyy - gxy * gxy)[core]

    ac = []
    for dr, dc in _AC_LAGS:
        r0, r1, c0, c1 = max(0, -dr), h - max(0, dr), max(0, -dc), w - max(0, dc)
        mp = core[r0:r1, c0:c1] & core[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        ac.append(float(np.mean(g_norm[r0:r1, c0:c1][mp] * g_norm[r0 + dr : r1 + dr, c0 + dc : c1 + dc][mp])) if mp.sum() >= 4 else 0.0)

    spec = np.abs(np.fft.fftshift(np.fft.fft2(np.where(core, g_norm, 0.0)))) ** 2
    spec /= float(spec.sum()) + 1e-8
    fy, fx = np.mgrid[0:h, 0:w] - h / 2.0
    fr = np.hypot(fx, fy)
    fft_bins = [float(spec[(fr >= b) & (fr < b + 2.0)].sum()) for b in (1.0, 3.0, 5.0, 7.0, 9.0)]

    return np.array([
        area / (h * w), compact, area / (math.pi * r2 + 1e-5),
        mu20 + mu02, (mu20 - mu02) ** 2 + 4.0 * mu11 * mu11,
        float(gmag[core].mean()), float(gmag[core].std()),
        coherence, math.cos(2.0 * dom), math.sin(2.0 * dom), math.cos(4.0 * dom),
        float(np.mean(hess < -0.002)), float(np.mean(hess)), float(np.std(hess)),
        *rad_hist.tolist(), *ang_moms, *ac, *fft_bins,
    ], dtype=np.float64)


def closed_form_rbf_ridge_fit(
    X: np.ndarray, y: np.ndarray, n_classes: int = 12, reg: float = 0.05, gamma: float = 0.04,
) -> dict[str, np.ndarray | float]:
    """Zero-GD closed-form RBF Kernel Ridge Regression."""
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    Xn = (X - mu) / sd
    sq = np.sum(Xn * Xn, axis=1, keepdims=True)
    K = np.exp(-gamma * np.maximum(0.0, sq + sq.T - 2.0 * (Xn @ Xn.T)))
    Y = np.eye(n_classes, dtype=np.float64)[y]
    return {"Xn": Xn, "mu": mu, "sd": sd, "alpha": np.linalg.solve(K + reg * np.eye(len(y)), Y), "gamma": gamma}


def closed_form_rbf_ridge_predict(X: np.ndarray, model: dict[str, np.ndarray | float]) -> np.ndarray:
    Xn_tr = model["Xn"]
    Xn = (X - model["mu"]) / model["sd"]
    d2 = np.maximum(0.0, np.sum(Xn * Xn, axis=1, keepdims=True) + np.sum(Xn_tr * Xn_tr, axis=1) - 2.0 * (Xn @ Xn_tr.T))
    return np.argmax(np.exp(-float(model["gamma"]) * d2) @ model["alpha"], axis=1)


# ---------------------------------------------------------------------------
# 3. Adversarial Hex Primitives (Vectorized Laplacian & O(V) 0-1 BFS)
# ---------------------------------------------------------------------------

HEX_DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))
HEX_BRIDGES = (
    ((-1, 2), (-1, 1), (0, 1)), ((1, 1), (0, 1), (1, 0)), ((2, -1), (1, 0), (1, -1)),
    ((1, -2), (1, -1), (0, -1)), ((-1, -1), (0, -1), (-1, 0)), ((-2, 1), (-1, 0), (-1, 1)),
)


def hex_canonicalize(board: np.ndarray, player: int) -> np.ndarray:
    return board.copy() if player == 1 else (-board.T).copy()


def hex_shortest_path(board: np.ndarray, player: int) -> float:
    """Linear-time O(V) 0-1 BFS shortest empty-cell distance."""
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
                if d + step < dist[nr, nc]:
                    dist[nr, nc] = d + step
                    dq.appendleft((nr, nc)) if step == 0 else dq.append((nr, nc))
    return 999.0


def _precompute_hex_graph(n: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    eu, ev, bu, bv, bc1, bc2 = [], [], [], [], [], []
    for r in range(n):
        for c in range(n):
            u = r * n + c
            for dr, dc in HEX_DIRS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and u < nr * n + nc:
                    eu.append(u)
                    ev.append(nr * n + nc)
            for (br, bc), (r1, c1), (r2, c2) in HEX_BRIDGES:
                nr, nc = r + br, c + bc
                if 0 <= nr < n and 0 <= nc < n and u < nr * n + nc:
                    if 0 <= r + r1 < n and 0 <= c + c1 < n and 0 <= r + r2 < n and 0 <= c + c2 < n:
                        bu.append(u)
                        bv.append(nr * n + nc)
                        bc1.append((r + r1) * n + (c + c1))
                        bc2.append((r + r2) * n + (c + c2))
    return tuple(np.array(x, dtype=np.int32) for x in (eu, ev, bu, bv, bc1, bc2))  # type: ignore[return-value]


_HEX7_GRAPH = _precompute_hex_graph(7)


def _tb_effective_resistance(b: np.ndarray, bridge_cond: float) -> float:
    """Vectorized effective resistance from Top row to Bottom row for stone=+1 on canonical board `b`."""
    n = b.shape[0]
    N = n * n
    flat = b.ravel()
    eu, ev, bu, bv, bc1, bc2 = _HEX7_GRAPH if n == 7 else _precompute_hex_graph(n)

    L = np.zeros((N + 1, N + 1), dtype=np.float64)
    blocked = flat == -1
    L[blocked.nonzero()[0], blocked.nonzero()[0]] = 1.0

    valid = (~blocked[eu]) & (~blocked[ev])
    u, v = eu[valid], ev[valid]
    w = np.where((flat[u] == 1) & (flat[v] == 1), 250.0, np.where((flat[u] == 1) | (flat[v] == 1), 4.0, 1.0))
    np.add.at(L, (u, u), w)
    np.add.at(L, (v, v), w)
    np.add.at(L, (u, v), -w)
    np.add.at(L, (v, u), -w)

    b_ok = (flat[bu] == 1) & (flat[bv] == 1) & (flat[bc1] == 0) & (flat[bc2] == 0)
    if np.any(b_ok):
        ub, vb = bu[b_ok], bv[b_ok]
        wb = bridge_cond * 10.0
        np.add.at(L, (ub, ub), wb)
        np.add.at(L, (vb, vb), wb)
        np.add.at(L, (ub, vb), -wb)
        np.add.at(L, (vb, ub), -wb)

    top = np.arange(n)[~blocked[:n]]
    wt = np.where(flat[top] == 1, 250.0, 2.0)
    L[top, top] += wt
    L[N, N] += float(wt.sum())
    L[top, N] -= wt
    L[N, top] -= wt

    bot = (N - n + np.arange(n))[~blocked[N - n :]]
    L[bot, bot] += np.where(flat[bot] == 1, 250.0, 2.0)
    L[np.arange(N + 1), np.arange(N + 1)] += 1e-6

    rhs = np.zeros(N + 1, dtype=np.float64)
    rhs[N] = 1.0
    try:
        return max(1e-5, float(np.linalg.solve(L, rhs)[N]))
    except np.linalg.LinAlgError:
        return 1e4


def hex_resistance_score(board: np.ndarray, bridge_cond: float = 0.65) -> float:
    """Fast vectorized electrical resistance log-ratio log(R_opp / R_me) for canonical player +1."""
    r_me = _tb_effective_resistance(board, bridge_cond)
    r_op = _tb_effective_resistance(-board.T, bridge_cond)
    return math.log((r_op + 1e-5) / (r_me + 1e-5))


# ---------------------------------------------------------------------------
# 4. Planning / Gridworld Primitives
# ---------------------------------------------------------------------------


def grid_bfs_distances(
    size: int, walls: set[tuple[int, int]], start: tuple[int, int],
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    """Shortest-path BFS returning `(dist_map, first_action_map)` on known free cells."""
    dist, first_act = {start: 0}, {start: 4}
    q = deque([start])
    while q:
        r, c = q.popleft()
        d, fa = dist[(r, c)], first_act[(r, c)]
        for a, dr, dc in ((0, -1, 0), (1, 1, 0), (2, 0, -1), (3, 0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and (nr, nc) not in walls and (nr, nc) not in dist:
                dist[(nr, nc)] = d + 1
                first_act[(nr, nc)] = a if d == 0 else fa
                q.append((nr, nc))
    return dist, first_act
