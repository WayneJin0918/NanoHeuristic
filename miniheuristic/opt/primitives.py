"""Verified Algorithmic Primitives Library (`Harness v2`) for Small-Model Heuristic Learning.

Empirical discovery from MiniHeuristic:
- Giving small models (e.g. Flash-Lite) prose hints (`Harness v1`) *hurts* performance
  (36.87 -> 32.65 MH-Score) because small models introduce subtle sign/indexing bugs when
  writing complex physics, vision, graph, or planning operators from scratch.
- By providing a compact, unit-tested, pure-NumPy/stdlib library of reusable domain-general
  primitives (zero neural nets, zero GD, zero task-specific answers), small models can focus
  on high-level policy composition, edge-case invariants, and derivative-free `AutoTuner`
  parameter optimization.
"""

from __future__ import annotations

import heapq
import math
from collections import deque

import numpy as np

# ---------------------------------------------------------------------------
# 1. Control Primitives
# ---------------------------------------------------------------------------


def smooth_blend(val: float, low: float, high: float) -> float:
    """Smooth cubic Hermite step in [0, 1] as val moves from low to high."""
    if high <= low:
        return 1.0 if val >= high else 0.0
    t = max(0.0, min(1.0, (val - low) / (high - low)))
    return t * t * (3.0 - 2.0 * t)


def swingup_energy_control(
    x: float,
    xd: float,
    cos_th: float,
    sin_th: float,
    thd: float,
    k_e: float = 1.8,
    k_x: float = 0.6,
    k_v: float = 0.5,
    omega_sq: float = 14.7,
) -> float:
    """Astrom-Furuta dimensionless energy-shaping swing-up acceleration with cart centering.

    Convention: theta=0 is upright (cos_th=1), positive force pushes cart right (+x),
    which induces negative angular acceleration when upright (cos_th > 0).
    Energy E = 0.5 * thd^2 / omega_sq + (cos_th - 1.0), so E=0 at upright rest.
    """
    energy_err = 0.5 * (thd * thd) / max(omega_sq, 1.0) + (cos_th - 1.0)
    # Pump energy when energy_err < 0; damp when energy_err > 0
    pump = k_e * energy_err * math.copysign(1.0, thd * cos_th + 1e-6)
    if abs(thd) < 0.15 and cos_th < -0.8:
        pump = 0.85 if (x <= 0.0) else -0.85
    return pump - k_x * x - k_v * xd


def upright_lqr_control(
    x: float,
    xd: float,
    sin_th: float,
    thd: float,
    tx: float,
    tv: float,
    k_th: float = 3.2,
    k_thd: float = 0.65,
    k_x: float = 0.55,
    k_v: float = 0.75,
) -> float:
    """Stabilizing full-state feedback for upright inverted pendulum + moving target.

    Note sign convention: when pole leans right (sin_th > 0), cart must accelerate RIGHT (+u)
    to catch it. To move cart right toward tx (x - tx < 0), cart first nudges slightly left
    to lean right, hence positive feedback on (x - tx) and (xd - tv)!
    """
    return k_th * sin_th + k_thd * thd + k_x * (x - tx) + k_v * (xd - tv)


# ---------------------------------------------------------------------------
# 2. Non-Neural Vision Primitives (Color-Shortcut-Free, Shift/Rot Tolerant)
# ---------------------------------------------------------------------------


def border_foreground_mask(img: np.ndarray, thresh: float = 0.16) -> tuple[np.ndarray, np.ndarray]:
    """Segment foreground object using border-median RGB distance (color-identity invariant).

    Returns (mask_bool [H,W], gray [H,W] float32).
    """
    h, w, _ = img.shape
    border = np.concatenate(
        [img[0, :, :], img[-1, :, :], img[1:-1, 0, :], img[1:-1, -1, :]], axis=0
    )
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(img - bg_med[None, None, :], axis=2)
    # Adaptive threshold relative to border noise
    b_dist = np.linalg.norm(border - bg_med[None, :], axis=1)
    adapt = max(thresh, float(np.percentile(b_dist, 90)) + 0.06)
    mask = dist > adapt
    if mask.sum() < 12:
        # Fallback to top-25% distance pixels
        mask = dist >= np.percentile(dist, 75)
    gray = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]).astype(np.float32)
    return mask, gray


def extract_invariant_shape_texture(img: np.ndarray, thresh: float = 0.16) -> np.ndarray:
    """Extract shift/rotation/color-invariant shape + texture feature vector from a 24x24x3 image."""
    mask, gray = border_foreground_mask(img, thresh=thresh)
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    area = float(len(ys))
    cy = float(ys.mean()) if area > 0 else h / 2.0
    cx = float(xs.mean()) if area > 0 else w / 2.0

    # --- Shape features (rotation & shift invariant) ---
    dy = ys.astype(np.float32) - cy
    dx = xs.astype(np.float32) - cx
    rad = np.sqrt(dx * dx + dy * dy) + 1e-6
    r_max = float(np.percentile(rad, 95)) + 1e-5
    r_norm = rad / r_max

    # Radial density histogram (8 bins)
    rad_hist, _ = np.histogram(r_norm, bins=8, range=(0.0, 1.1), density=True)
    # Complex angular moments |mean((dx + i*dy)^m / r^m)| for m=2,3,4,6,8 (detects 2/3/4-fold symmetry!)
    ang = np.arctan2(dy, dx)
    ang_moms = [float(np.abs(np.mean(np.exp(1j * m * ang)))) for m in (2, 3, 4, 5, 6, 8)]
    # Compactness & perimeter
    mf = mask.astype(np.float32)
    perim = float(
        np.abs(np.diff(mf, axis=0)).sum() + np.abs(np.diff(mf, axis=1)).sum()
    )
    compact = (4.0 * math.pi * area) / (perim * perim + 1e-5)
    # Central inertia moments
    mu20 = float(np.mean(dx * dx)) / (r_max * r_max)
    mu02 = float(np.mean(dy * dy)) / (r_max * r_max)
    mu11 = float(np.mean(dx * dy)) / (r_max * r_max)
    hu1 = mu20 + mu02
    hu2 = (mu20 - mu02) ** 2 + 4.0 * mu11 * mu11
    fill_ratio = area / (math.pi * r_max * r_max + 1e-5)

    # --- Texture features (interior gradients, structure tensor, Hessian, 2D FFT radial) ---
    # Erode mask by 1 pixel so object boundary doesn't contaminate texture
    core = mask.copy()
    core[1:-1, 1:-1] = (
        mask[1:-1, 1:-1]
        & mask[:-2, 1:-1]
        & mask[2:, 1:-1]
        & mask[1:-1, :-2]
        & mask[1:-1, 2:]
    )
    if core.sum() < 8:
        core = mask

    gy, gx = np.gradient(gray)
    gmag = np.sqrt(gx * gx + gy * gy)
    gxx, gxy = np.gradient(gx)
    _, gyy = np.gradient(gy)

    # Normalize gray inside core for illumination invariance
    core_vals = gray[core]
    c_std = float(core_vals.std()) + 1e-5
    g_norm = (gray - float(core_vals.mean())) / c_std

    # Structure tensor coherence (1D stripes have high coherence ~1; dots/checker have low coherence ~0)
    jxx = float(np.mean((gx * gx)[core]))
    jyy = float(np.mean((gy * gy)[core]))
    jxy = float(np.mean((gx * gy)[core]))
    tr = jxx + jyy + 1e-8
    coherence = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy)) / tr
    # Principal gradient orientation relative to horizontal (helps distinguish horiz vs diag stripes)
    dom_ang = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
    ang_cos2 = math.cos(2.0 * dom_ang)
    ang_sin2 = math.sin(2.0 * dom_ang)
    ang_cos4 = math.cos(4.0 * dom_ang)

    # Rotation-invariant Hessian determinant (negative = saddle/checker, ~0 = 1D stripe)
    hess_det = (gxx * gyy - gxy * gxy)[core]
    hess_neg_frac = float(np.mean(hess_det < -0.002))
    hess_mean = float(np.mean(hess_det))
    hess_std = float(np.std(hess_det))

    # Directional lag-1 & lag-2 autocorrelations inside core
    ac_feats = []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0), (2, 2), (2, -2)):
        r0, r1 = max(0, -dr), h - max(0, dr)
        c0, c1 = max(0, -dc), w - max(0, dc)
        m_pair = core[r0:r1, c0:c1] & core[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        if m_pair.sum() >= 4:
            v1 = g_norm[r0:r1, c0:c1][m_pair]
            v2 = g_norm[r0 + dr : r1 + dr, c0 + dc : c1 + dc][m_pair]
            ac_feats.append(float(np.mean(v1 * v2)))
        else:
            ac_feats.append(0.0)

    # 2D FFT radial spectrum on masked normalized core
    fft_in = np.where(core, g_norm, 0.0)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(fft_in))) ** 2
    spec /= float(spec.sum()) + 1e-8
    fy, fx = np.mgrid[0:h, 0:w] - h / 2.0
    fr = np.sqrt(fx * fx + fy * fy)
    fft_bins = [
        float(spec[(fr >= b) & (fr < b + 2.0)].sum()) for b in (1.0, 3.0, 5.0, 7.0, 9.0)
    ]

    return np.array(
        [
            area / (h * w),
            compact,
            fill_ratio,
            hu1,
            hu2,
            float(gmag[core].mean()),
            float(gmag[core].std()),
            coherence,
            ang_cos2,
            ang_sin2,
            ang_cos4,
            hess_neg_frac,
            hess_mean,
            hess_std,
            *rad_hist.tolist(),
            *ang_moms,
            *ac_feats,
            *fft_bins,
        ],
        dtype=np.float64,
    )


def closed_form_rbf_ridge_fit(
    X: np.ndarray, y: np.ndarray, n_classes: int = 12, reg: float = 0.05, gamma: float = 0.04
) -> dict[str, np.ndarray | float]:
    """Zero-GD closed-form RBF Kernel Ridge Regression."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Xn = (X - mu) / sd
    sq = np.sum(Xn * Xn, axis=1, keepdims=True)
    d2 = np.maximum(0.0, sq + sq.T - 2.0 * (Xn @ Xn.T))
    K = np.exp(-gamma * d2)
    Y = np.zeros((len(y), n_classes), dtype=np.float64)
    Y[np.arange(len(y)), y] = 1.0
    alpha = np.linalg.solve(K + reg * np.eye(len(y)), Y)
    return {"Xn": Xn, "mu": mu, "sd": sd, "alpha": alpha, "gamma": gamma}


def closed_form_rbf_ridge_predict(X: np.ndarray, model: dict[str, np.ndarray | float]) -> np.ndarray:
    """Predict class labels from fitted RBF Kernel Ridge model."""
    Xn_tr = model["Xn"]
    Xn = (X - model["mu"]) / model["sd"]
    sq_te = np.sum(Xn * Xn, axis=1, keepdims=True)
    sq_tr = np.sum(Xn_tr * Xn_tr, axis=1, keepdims=True).T
    d2 = np.maximum(0.0, sq_te + sq_tr - 2.0 * (Xn @ Xn_tr.T))
    K = np.exp(-float(model["gamma"]) * d2)
    scores = K @ model["alpha"]
    return np.argmax(scores, axis=1)


# ---------------------------------------------------------------------------
# 3. Adversarial Hex Primitives
# ---------------------------------------------------------------------------

HEX_DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))
HEX_BRIDGES = (
    ((-1, 2), (-1, 1), (0, 1)),
    ((1, 1), (0, 1), (1, 0)),
    ((2, -1), (1, 0), (1, -1)),
    ((1, -2), (1, -1), (0, -1)),
    ((-1, -1), (0, -1), (-1, 0)),
    ((-2, 1), (-1, 0), (-1, 1)),
)


def hex_canonicalize(board: np.ndarray, player: int) -> np.ndarray:
    """Map board so current player is always +1 connecting Top(0) to Bottom(N-1)."""
    return board.copy() if player == 1 else (-board.T).copy()


def hex_shortest_path(board: np.ndarray, player: int) -> float:
    """0-1 Dijkstra shortest empty-cell distance for `player`."""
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


def hex_resistance_score(board: np.ndarray, bridge_cond: float = 0.65) -> float:
    """Fast electrical resistance log-ratio log(R_opp / R_me) for canonical player +1."""
    n = board.shape[0]
    N = n * n

    def _eff_res(p: int) -> float:
        # Conductance: own stone = 1e4, empty = 1.0, opponent = blocked
        # Solve Laplacian with source node N (top/left) and sink node N+1 (bottom/right)
        L = np.zeros((N + 1, N + 1), dtype=np.float64)
        b = np.zeros(N + 1, dtype=np.float64)
        b[N] = 1.0
        for r in range(n):
            for c in range(n):
                v = board[r, c]
                if v == -p:
                    L[r * n + c, r * n + c] = 1.0
                    continue
                u = r * n + c
                for dr, dc in HEX_DIRS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < n and 0 <= nc < n and board[nr, nc] != -p:
                        w = 250.0 if (v == p and board[nr, nc] == p) else (4.0 if (v == p or board[nr, nc] == p) else 1.0)
                        v_idx = nr * n + nc
                        L[u, u] += w
                        L[u, v_idx] -= w
                # Virtual 2-bridge conductance when both carriers empty
                if v == p:
                    for (br, bc), (c1r, c1c), (c2r, c2c) in HEX_BRIDGES:
                        nr, nc = r + br, c + bc
                        if 0 <= nr < n and 0 <= nc < n and board[nr, nc] == p:
                            r1, c1 = r + c1r, c + c1c
                            r2, c2 = r + c2r, c + c2c
                            if (
                                0 <= r1 < n and 0 <= c1 < n and board[r1, c1] == 0
                                and 0 <= r2 < n and 0 <= c2 < n and board[r2, c2] == 0
                            ):
                                v_idx = nr * n + nc
                                L[u, u] += bridge_cond * 10.0
                                L[u, v_idx] -= bridge_cond * 10.0
                # Connect source (node N) and ground (sink, implicit V=0)
                if (p == 1 and r == 0) or (p == -1 and c == 0):
                    w = 250.0 if v == p else 2.0
                    L[u, u] += w
                    L[N, N] += w
                    L[u, N] -= w
                    L[N, u] -= w
                if (p == 1 and r == n - 1) or (p == -1 and c == n - 1):
                    w = 250.0 if v == p else 2.0
                    L[u, u] += w
        L[np.arange(N + 1), np.arange(N + 1)] += 1e-6
        try:
            V = np.linalg.solve(L, b)
            return max(1e-5, float(V[N]))
        except np.linalg.LinAlgError:
            return 1e4

    r_me = _eff_res(1)
    r_op = _eff_res(-1)
    return math.log((r_op + 1e-5) / (r_me + 1e-5))


# ---------------------------------------------------------------------------
# 4. Planning / Gridworld Primitives
# ---------------------------------------------------------------------------


def grid_bfs_distances(
    size: int, walls: set[tuple[int, int]], start: tuple[int, int]
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
    """Run BFS from `start` on known free cells.

    Returns:
      - dist: map pos -> shortest step count
      - first_act: map pos -> first action (0=UP,1=DOWN,2=LEFT,3=RIGHT) along shortest path
    """
    dist: dict[tuple[int, int], int] = {start: 0}
    first_act: dict[tuple[int, int], int] = {start: 4}
    q = deque([start])
    dirs = ((0, -1, 0), (1, 1, 0), (2, 0, -1), (3, 0, 1))
    while q:
        r, c = q.popleft()
        d = dist[(r, c)]
        fa = first_act[(r, c)]
        for a, dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and (nr, nc) not in walls and (nr, nc) not in dist:
                dist[(nr, nc)] = d + 1
                first_act[(nr, nc)] = a if d == 0 else fa
                q.append((nr, nc))
    return dist, first_act
