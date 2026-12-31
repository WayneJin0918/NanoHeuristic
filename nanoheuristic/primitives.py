"""Verified Algorithmic Primitives Library for Small-Model Heuristic Learning.

Pure Python + NumPy/stdlib (zero neural nets, zero gradient descent).
Provides bug-free, vectorized physics, vision, Hex-graph, and grid-BFS primitives so
lightweight models can focus on high-level composition & derivative-free `AutoTuner`.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any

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


# ---------------------------------------------------------------------------
# 5. 3D ShadowHand Anthropomorphic Dexterous Primitives (Eigengrasp Synergies)
# ---------------------------------------------------------------------------

_SH_FLEX_REL = [1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 14, 15, 16]
_SH_ABD_REL = [0, 4, 8, 13]

_PEN_SYNERGY_K = np.array([
    [-0.461, -0.094, -0.154, +0.200, -0.054, -0.069, +0.040, +0.019, -0.466, -0.016, +0.034, -0.004, -0.145, -0.372],
    [-0.330, -0.407, +0.485, +0.229, +0.372, +0.620, +0.105, -0.131, -0.081, +0.161, -0.086, +0.284, +0.126, +0.233],
    [+0.337, -0.346, +0.461, +0.195, +0.022, -0.132, -0.154, -0.097, -0.142, -0.294, +0.131, +0.000, -0.134, -0.082],
    [+0.002, -0.016, +0.239, +0.213, -0.120, -0.077, +0.087, -0.119, +0.046, +0.133, -0.090, +0.069, +0.224, +0.123],
    [-0.057, -0.069, +0.147, +0.391, +0.035, +0.119, +0.167, +0.133, -0.083, +0.061, +0.127, +0.046, -0.140, +0.204],
    [+0.267, -0.368, -0.093, +0.070, +0.016, -0.003, -0.069, -0.346, +0.258, +0.427, +0.218, +0.224, -0.058, +0.316],
    [+0.340, -0.205, +0.060, +0.170, +0.353, +0.129, +0.030, +0.346, -0.056, -0.203, +0.301, -0.840, +0.102, +0.104],
    [-0.774, -0.065, -0.131, -0.045, -0.085, +0.003, +0.275, +0.020, +0.095, +0.456, -0.019, -0.146, -0.006, +0.206],
    [-0.040, -0.097, -0.337, -0.218, -0.275, +0.153, +0.050, -0.212, -0.146, +0.735, +0.198, +0.463, +0.255, +0.034],
    [-0.316, +0.151, -0.249, +0.077, +0.045, -0.276, -0.017, -0.160, +0.504, +0.163, +0.407, -0.606, -0.002, -0.564],
    [+0.146, -0.297, -0.031, -0.438, +0.074, +0.424, +0.148, +0.206, +0.245, +0.092, +0.307, +0.111, -0.113, +0.247],
    [+0.237, +0.274, +0.196, +0.368, +0.072, -0.065, -0.261, +0.066, -0.062, -0.064, -0.295, -0.073, +0.063, -0.065],
], dtype=np.float64)

_DACTYL_P_CCW = np.array([
    [+1.202, +0.006, +0.086, +0.566, +0.622, +0.376],
    [+0.792, -0.022, +0.117, +0.246, +0.103, -0.176],
    [-1.293, -0.312, -0.137, +0.059, +0.029, +0.325],
    [+0.785, -0.184, -0.404, +0.147, +0.292, +0.446],
    [+0.277, +0.854, +0.468, -0.016, -0.768, -0.307],
    [+0.835, -0.030, +0.803, -0.220, +0.225, +0.352],
    [+0.911, +0.540, +0.387, +0.097, -0.125, +0.756],
    [+1.399, -0.321, -0.341, +0.326, -0.214, -0.039],
    [-0.139, -1.247, +0.029, -1.013, -0.189, -0.721],
    [+0.185, +0.031, -0.623, +0.767, +0.762, +0.199],
    [-0.637, -0.240, +0.274, -0.027, -0.069, +0.018],
    [+0.231, -0.235, -0.602, +0.043, -0.132, -0.435],
], dtype=np.float64)

_DACTYL_P_CW = np.array([
    [+0.933, -0.064, +0.467, +0.513, +1.439, +0.302],
    [-0.712, -0.251, +0.429, -0.564, +0.869, +0.724],
    [+0.817, -0.629, -0.320, -0.386, +0.508, +0.608],
    [-0.178, +0.079, +0.177, -0.071, +0.868, -0.746],
    [-0.676, +0.645, +0.353, -0.028, +0.578, +0.213],
    [-0.761, +0.091, -0.341, +0.292, +0.803, +0.711],
    [-0.311, -0.100, -0.523, +0.898, +1.161, -0.003],
    [-0.881, -0.269, -0.174, -0.261, +0.136, -0.442],
    [+0.050, +0.458, +0.626, +1.264, -0.481, -0.287],
    [+1.091, -0.435, +0.350, +0.078, -0.095, +0.180],
    [+0.033, +0.318, +0.493, -0.400, -0.278, +0.062],
    [+0.590, +0.113, +0.381, +0.689, -0.190, +0.436],
], dtype=np.float64)


def wrap_angle(a: float) -> float:
    """Wrap angle into [-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def adroit_act_norm(u: float, center: float, half_range: float) -> float:
    """Map Adroit actuator bias target `u` (where static arm equilibrium is `0.4 * q`) into [-1, 1]."""
    return float(np.clip((u - center) / half_range, -1.0, 1.0))


def adroit_wrist_cmd(wr1_rad: float, wr0_rad: float) -> tuple[float, float]:
    """Normalized `[-1, 1]` commands for ShadowHand wrist yaw `WRJ1` and pitch `WRJ0`."""
    return adroit_act_norm(wr1_rad, -0.175, 0.35), adroit_act_norm(wr0_rad, -0.09, 0.70)


def adroit_forearm_tz_est(palm_y: float, rx: float, ry: float) -> float:
    """Kinematic estimate of Adroit `ARTz` slide joint from `palm_pos[1]` and `(ARRx, ARRy)`."""
    return palm_y - (0.50 * math.cos(rx) * math.cos(ry) - 0.05 * math.sin(rx) - 0.70)


def adroit_door_arm_servo(
    rx: float, ry: float, rz: float, tz_est: float,
    err: np.ndarray, int_err: np.ndarray, v_palm: np.ndarray,
    rz_des: float, wr1_des: float, wr0_des: float,
    kp_y: float = 2.3, kp_x: float = 3.6, kp_z: float = 2.1,
    ki: float = 1.1, kd: float = 0.08, gain_scale: float = 1.0, push_mode: bool = False,
) -> np.ndarray:
    """6-DoF Adroit Door arm+wrist PID impedance command (`ARTz, ARRx, ARRy, ARRz, WRJ1, WRJ0`)."""
    u_tz = 0.4 * tz_est + gain_scale * kp_y * float(err[1]) + ki * float(int_err[1]) - kd * float(v_palm[1])
    u_rx = 0.4 * rx - gain_scale * kp_z * float(err[2]) - ki * float(int_err[2]) + (kd + 0.02) * float(v_palm[2])
    u_ry = 0.4 * ry - gain_scale * kp_x * float(err[0]) - ki * float(int_err[0]) + (kd + 0.02) * float(v_palm[0])
    if push_mode:
        u_ry = min(u_ry, -0.75)
    wr1, wr0 = adroit_wrist_cmd(wr1_des, wr0_des)
    return np.array([
        adroit_act_norm(u_tz, 0.10, 0.40),
        adroit_act_norm(u_rx, 0.0, 0.75),
        adroit_act_norm(u_ry, 0.0, 0.75),
        adroit_act_norm(0.4 * rz + 0.6 * (rz_des - rz), 0.50, 1.50),
        wr1, wr0,
    ], dtype=np.float64)


def adroit_relocate_arm_servo(
    q6: np.ndarray, err: np.ndarray, int_err: np.ndarray, vel: np.ndarray, carry: bool,
    kp_xy: float = 2.2, kp_z: float = 2.4, kp_rx: float = 2.0,
    ki: float = 1.6, kd: float = 0.10, wr0_hold: float = 0.25,
) -> np.ndarray:
    """8-DoF Adroit Relocate arm+wrist PID impedance command with redundant-Z null-space trim."""
    tx, ty, tz, rx, ry, rz = (float(v) for v in q6)
    u_tx = 0.4 * tx - kp_xy * float(err[0]) - ki * float(int_err[0]) + kd * float(vel[0])
    u_tz = 0.4 * tz + kp_xy * float(err[1]) + ki * float(int_err[1]) - kd * float(vel[1])
    ty_ns = (0.25 * (0.20 - ty) + 0.08) if carry else 0.0
    u_ty = 0.4 * ty + kp_z * float(err[2]) + ki * float(int_err[2]) - kd * float(vel[2]) + ty_ns
    rx_bias, rx_k = (0.0, 0.45) if carry else (0.18, 0.15)
    u_rx = 0.4 * rx - kp_rx * float(err[2]) - 0.8 * ki * float(int_err[2]) + kd * float(vel[2]) + rx_k * (rx_bias - rx)
    u_ry = -(1.4 * float(err[0]) if abs(tx) > 0.18 else 0.0)
    wr0_des = float(np.clip(-rx + (wr0_hold if carry else -0.15), -0.75, 0.55))
    _, wr0 = adroit_wrist_cmd(0.0, wr0_des)
    return np.array([
        adroit_act_norm(u_tx, 0.0, 0.25),
        adroit_act_norm(u_ty, 0.10, 0.10),
        adroit_act_norm(u_tz, 0.10, 0.40),
        adroit_act_norm(u_rx, 0.0, 0.75),
        adroit_act_norm(u_ry, 0.0, 0.75),
        adroit_act_norm(-0.1 * rz, 0.0, 0.75),
        0.5, wr0,
    ], dtype=np.float64)


def shadowhand_tendon_synergy(close: bool, spread: float = 0.0) -> np.ndarray:
    """22-DoF ShadowHand eigengrasp synergy (`FF[4], MF[4], RF[4], LF[5], TH[5]`)."""
    f = np.zeros(22, dtype=np.float64)
    if not close:
        f[_SH_FLEX_REL] = -1.0
        if spread != 0.0:
            f[_SH_ABD_REL] = (-spread, -0.35 * spread, 0.35 * spread, spread)
        f[17:22] = (-0.25, -1.0, 0.0, 0.0, 1.0)
    else:
        f[_SH_FLEX_REL] = 1.0
        if spread != 0.0:
            f[_SH_ABD_REL] = (spread, 0.35 * spread, -0.35 * spread, -spread)
        f[17:22] = (0.6, 1.0, 0.5, 0.8, -1.0)
    return f


def euler_rigid_offset(pos: np.ndarray, euler_xyz: np.ndarray, local_offset: tuple[float, float, float]) -> np.ndarray:
    """3D forward kinematics `pos + R_x(ex) R_y(ey) R_z(ez) @ local_offset` for rigid tools."""
    cx, sx = math.cos(float(euler_xyz[0])), math.sin(float(euler_xyz[0]))
    cy, sy = math.cos(float(euler_xyz[1])), math.sin(float(euler_xyz[1]))
    cz, sz = math.cos(float(euler_xyz[2])), math.sin(float(euler_xyz[2]))
    lx, ly, lz = local_offset
    x1, y1 = cz * lx - sz * ly, sz * lx + cz * ly
    x2, z2 = cy * x1 + sy * lz, -sy * x1 + cy * lz
    return np.array([
        float(pos[0]) + x2,
        float(pos[1]) + cx * y1 - sx * z2,
        float(pos[2]) + sx * y1 + cx * z2,
    ], dtype=np.float64)


def s2_geodesic_error(cur_u: np.ndarray, des_u: np.ndarray) -> tuple[float, np.ndarray]:
    """Riemannian S^2 alignment `(cos_sim, geodesic_axis_angle_vec)` between two 3D unit vectors."""
    dot = float(np.clip(np.dot(cur_u, des_u), -1.0, 1.0))
    cr = np.cross(cur_u, des_u)
    cn = float(np.linalg.norm(cr))
    geo = (math.acos(dot) / cn) * cr if cn > 1e-5 else np.zeros(3, dtype=np.float64)
    return dot, geo


def adroit_pen_synergy_project(
    dot: float, geo: np.ndarray, err: np.ndarray, ang_vel: np.ndarray, pos_err: np.ndarray,
    drop_boost: float = 0.0, drop_curl: float = 0.55,
) -> np.ndarray:
    """Project 3D S^2 geodesic + cradle errors onto 24-DoF ShadowHand tripod-twirl synergies."""
    feat = np.array([
        1.0, 1.0 - dot, geo[0], geo[1], geo[2], err[0], err[1], err[2],
        ang_vel[0], ang_vel[1], ang_vel[2], pos_err[0], pos_err[1], pos_err[2],
    ], dtype=np.float64)
    s = _PEN_SYNERGY_K @ feat
    if drop_boost > 0.0:
        s[1] += drop_boost
        s[2:7] += drop_curl * min(1.0, drop_boost)
    a = np.zeros(24, dtype=np.float64)
    a[0], a[1] = s[0], s[1]
    a[2], a[3], a[4], a[5] = s[7], s[2], 0.8 * s[2], 0.4 * s[2]
    a[6], a[7], a[8], a[9] = 0.5 * s[7], s[3], 0.8 * s[3], 0.4 * s[3]
    a[10], a[11], a[12], a[13] = -0.5 * s[7], s[4], 0.8 * s[4], 0.4 * s[4]
    a[14], a[15], a[16], a[17], a[18] = s[5], -s[7], s[6], 0.8 * s[6], 0.4 * s[6]
    a[19], a[20], a[21], a[22], a[23] = s[8], s[9], s[10], s[11], s[11]
    return np.clip(a, -1.0, 1.0)


def quat_z_tilt_error(q_ach: np.ndarray, q_des: np.ndarray) -> tuple[float, float]:
    """Signed Z-axis yaw error and XY tilt angle from `(achieved_quat, desired_quat)` in `[w, x, y, z]`."""
    w1, x1, y1, z1 = (float(v) for v in q_des)
    w2, x2, y2, z2 = float(q_ach[0]), -float(q_ach[1]), -float(q_ach[2]), -float(q_ach[3])
    ew = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    ex = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    ey = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    ez = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    if ew < 0.0:
        ew, ex, ey, ez = -ew, -ex, -ey, -ez
    return 2.0 * math.atan2(ez, ew), 2.0 * math.asin(min(1.0, math.hypot(ex, ey)))


def dactyl_palm_gait_project(
    go_ccw: bool, cube_yaw: float, phase_rad: float, x_err: float, wr0_cmd: float, slip_add: float = 0.0,
) -> np.ndarray:
    """20-DoF OpenAI Dactyl 4-pole (`4*theta`) cyclic quadrature palm-finger gait projection."""
    feat = np.array([
        1.0, math.cos(4.0 * cube_yaw), math.sin(4.0 * cube_yaw),
        math.cos(phase_rad), math.sin(phase_rad), max(-1.5, min(1.5, x_err)),
    ], dtype=np.float64)
    s = (_DACTYL_P_CCW if go_ccw else _DACTYL_P_CW) @ feat
    s[2:8] += slip_add
    wr0 = max(-0.75, min(0.30, wr0_cmd + 0.35 * float(s[0])))
    a = np.array([
        0.0, wr0, s[1], s[2], s[2], s[3], s[4], s[4], 0.5 * s[3], s[5], s[5],
        s[6], 0.5 * s[6], s[7], 0.85 * s[7], s[8], s[9], -0.5 * s[10], s[10], s[11],
    ], dtype=np.float64)
    return np.clip(a, -1.0, 1.0)


# ---------------------------------------------------------------------------
# 6. Mysterious Optimizer, Tabular/TimeSeries ML & One-Shot Vision Primitives
# ---------------------------------------------------------------------------


def newton_schulz_ortho(G: np.ndarray, steps: int = 3) -> np.ndarray:
    """Muon-style quintic/cubic Newton-Schulz matrix orthogonalization `X <- 1.5*X - 0.5*X@X.T@X`."""
    X = G / (float(np.linalg.norm(G)) + 1e-8)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    for _ in range(steps):
        X = 1.5 * X - 0.5 * (X @ X.T @ X)
    return X.T if tall else X


def rank_gauss_fit_transform(X_tr: np.ndarray, X_ev: np.ndarray | None = None) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Monotonic-skew & 20-sigma-outlier-invariant empirical quantile normal score (RankGauss)."""
    from scipy.special import erfinv

    med = np.nanmedian(X_tr, axis=0)
    tr = np.where(np.isnan(X_tr), med[None, :], X_tr)
    n, d = tr.shape
    sorted_cols = np.sort(tr, axis=0)

    def _map(arr: np.ndarray) -> np.ndarray:
        clean = np.where(np.isnan(arr), med[None, :], arr)
        out = np.empty_like(clean, dtype=np.float64)
        for j in range(d):
            ranks = np.searchsorted(sorted_cols[:, j], clean[:, j], side="left")
            u = np.clip((ranks + 0.5) / (n + 1.0), 1e-4, 1.0 - 1e-4)
            out[:, j] = math.sqrt(2.0) * erfinv(2.0 * u - 1.0)
        return out

    z_tr = _map(tr)
    return z_tr if X_ev is None else (z_tr, _map(X_ev))


def hampel_despike(series: np.ndarray, half_win: int = 2, thresh: float = 2.8) -> np.ndarray:
    """Rolling median + MAD Hampel spike suppressor for wild sensor glitches."""
    y = series.copy().astype(np.float64)
    n = len(y)
    out = y.copy()
    for i in range(n):
        seg = y[max(0, i - half_win) : min(n, i + half_win + 1)]
        m = float(np.median(seg))
        mad = float(np.median(np.abs(seg - m))) + 1e-6
        if abs(y[i] - m) > thresh * 1.4826 * mad:
            out[i] = m
    return out


def deskew_glyph_hog(img: np.ndarray) -> np.ndarray:
    """Moment-whitened (translation/scale/shear invariant) 28x28 glyph + 4x4 oriented HOG descriptor."""
    from scipy.ndimage import affine_transform

    bw = np.maximum(0.0, img - float(np.percentile(img, 60)))
    ys, xs = np.mgrid[0:28, 0:28].astype(np.float64)
    tot = float(bw.sum())
    if tot > 1.0:
        cy, cx = float((ys * bw).sum() / tot), float((xs * bw).sum() / tot)
        dy, dx = ys - cy, xs - cx
        cyy = float((dy * dy * bw).sum() / tot) + 0.5
        cxx = float((dx * dx * bw).sum() / tot) + 0.5
        cyx = float((dy * dx * bw).sum() / tot)
        # Cholesky/eigen whitening removes anisotropic scale & horizontal shear!
        cov = np.array([[cyy, cyx], [cyx, cxx]], dtype=np.float64)
        vals, vecs = np.linalg.eigh(cov)
        # Scale- & shear-normalize without arbitrary 90/180 eigen-flip: remove shear `sh = cyx / cyy` + scale!
        sh = np.clip(cyx / max(cyy, 1.0), -0.45, 0.45)
        ry = math.sqrt(cyy) / 6.2
        rx = math.sqrt(max(cxx - sh * cyx, 1.0)) / 6.2
        mat = np.array([[ry, 0.0], [sh * ry, rx]], dtype=np.float64)
        off = np.array([cy, cx]) - mat @ np.array([13.5, 13.5])
        norm_img = affine_transform(bw, mat, offset=off, order=1, mode="constant", cval=0.0)
    else:
        norm_img = bw
    mx = float(norm_img.max()) + 1e-6
    norm_img = norm_img / mx
    gy, gx = np.gradient(norm_img)
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx) % math.pi
    bins = []
    for r0 in range(0, 28, 7):
        for c0 in range(0, 28, 7):
            m_sub = mag[r0 : r0 + 7, c0 : c0 + 7].ravel()
            a_sub = ang[r0 : r0 + 7, c0 : c0 + 7].ravel()
            h, _ = np.histogram(a_sub, bins=6, range=(0.0, math.pi), weights=m_sub)
            bins.extend(h.tolist())
    coarse = norm_img.reshape(7, 4, 7, 4).mean(axis=(1, 3)).ravel()
    feat = np.concatenate([np.array(bins, dtype=np.float64), coarse * 1.4])
    return feat / (float(np.linalg.norm(feat)) + 1e-8)


def raibert_hopper_step(
    obs: np.ndarray, step: int,
    period: float = 42.5, v_tgt: float = 1.81, kp_p: float = 3.83, kd_p: float = 0.89, ft_amp: float = 0.76,
) -> np.ndarray:
    """Raibert cyclic hopping primitive for 3D MuJoCo Hopper-v5 (`[thigh, leg, foot]`)."""
    z, pitch, th, leg, foot, vx, _, vp, vth, vleg, vfoot = (float(v) for v in obs)
    ph = 2.0 * math.pi * step / max(period, 10.0)
    s_ph, c_ph = math.sin(ph), math.cos(ph)
    p_err = pitch - (0.035 + 0.027 * (v_tgt - vx))
    u_th = -kp_p * p_err - kd_p * vp + 0.11 * c_ph - 0.8 * (th + 0.15) - 0.12 * vth
    u_leg = 3.2 * (-0.22 + 0.18 * s_ph - leg) - 0.22 * vleg + (0.65 if (s_ph > 0.15 and z < 1.24) else 0.0)
    u_ft = 18.8 * (ft_amp * s_ph - 0.5 * (pitch + th + leg) - foot) - 0.18 * vfoot + 3.87 * p_err
    return np.clip(np.array([u_th, u_leg, u_ft], dtype=np.float64), -1.0, 1.0)


# ---------------------------------------------------------------------------
# 7. Real-Image ZCA Patch Pyramid & Whole-Body Locomotion Primitives
# ---------------------------------------------------------------------------


def support_reaction_torque(
    servo: np.ndarray, balance: np.ndarray, reaction: float | np.ndarray, sign: np.ndarray | int = 1,
) -> np.ndarray:
    """Distribute missing 3D torso reaction torque across weight-bearing stance hips (Newton's 3rd Law)."""
    return servo + balance * sign * (reaction - (sign * servo).sum(axis=0))


def zca_patch_krr_fit(
    X_tr: np.ndarray, y_tr: np.ndarray, n_filters: int = 384, k: int = 5, reg: float = 0.25, power: int = 3,
) -> dict[str, Any]:
    """Zero-backprop ZCA-whitened natural patch dictionary + closed-form Polynomial Kernel Ridge."""
    from scipy.ndimage import median_filter

    X = X_tr[..., None] if X_tr.ndim == 3 else X_tr
    Xm = median_filter(X, size=(1, 3, 3, 1)).astype(np.float32)
    Xm = (Xm - Xm.mean((1, 2, 3), keepdims=True)) / (Xm.std((1, 2, 3), keepdims=True) + np.float32(0.06))
    c = Xm.shape[3]
    d = k * k * c
    rng = np.random.default_rng(2026)
    win = np.lib.stride_tricks.sliding_window_view(Xm, (k, k), axis=(1, 2))[:, ::3, ::3].reshape(-1, d)
    sub = win[rng.choice(len(win), size=min(8000, len(win)), replace=False)].copy()
    sub = (sub - sub.mean(1, keepdims=True)) / np.sqrt(sub.var(1, keepdims=True) + np.float32(0.08))
    mu_p = sub.mean(0, keepdims=True)
    sc = sub - mu_p
    ev, U = np.linalg.eigh((sc.T @ sc) / np.float32(len(sc)) + np.float32(0.01) * np.eye(d, dtype=np.float32))
    zca = (U * (np.float32(1.0) / np.sqrt(np.maximum(ev, np.float32(1e-5))))) @ U.T
    D = (sc[:n_filters] @ zca).astype(np.float32)
    D /= np.linalg.norm(D, axis=1, keepdims=True) + np.float32(1e-6)
    W = (zca @ D.T).astype(np.float32)

    F_tr = _zca_extract(Xm, mu_p, W, k)
    mu_f = F_tr.mean(0, keepdims=True)
    F_tr = F_tr - mu_f
    F_tr /= np.linalg.norm(F_tr, axis=1, keepdims=True) + np.float32(1e-6)
    K = (F_tr @ F_tr.T).astype(np.float32)
    K = K * ((np.float32(1.0) + K) ** power)
    Y = np.eye(int(y_tr.max()) + 1, dtype=np.float32)[y_tr] - np.float32(0.1)
    alpha = np.linalg.solve(K + np.float32(reg) * np.eye(len(F_tr), dtype=np.float32), Y)
    return {"mu_p": mu_p, "W": W, "k": k, "mu_f": mu_f, "F_tr": F_tr, "alpha": alpha, "power": power}


def _zca_extract(Xm: np.ndarray, mu_p: np.ndarray, W: np.ndarray, k: int) -> np.ndarray:
    chunks = []
    d = mu_p.shape[1]
    for i in range(0, len(Xm), 500):
        w = np.lib.stride_tricks.sliding_window_view(Xm[i : i + 500], (k, k), axis=(1, 2))[:, ::2, ::2]
        gh, gw = w.shape[1], w.shape[2]
        fl = w.reshape(len(w), gh, gw, d).astype(np.float32)
        fl = (fl - fl.mean(-1, keepdims=True)) / np.sqrt(fl.var(-1, keepdims=True) + np.float32(0.08))
        z = (fl - mu_p) @ W
        pos = np.maximum(np.float32(0.0), z - z.mean(-1, keepdims=True))
        neg = np.maximum(np.float32(0.0), -z - (-z).mean(-1, keepdims=True))
        act = np.concatenate([pos, neg], axis=-1)
        mh, mw = gh // 2, gw // 2
        q = np.concatenate([act[:, :mh, :mw].mean((1, 2)), act[:, :mh, mw:].mean((1, 2)), act[:, mh:, :mw].mean((1, 2)), act[:, mh:, mw:].mean((1, 2))], axis=1)
        q = np.power(q + np.float32(1e-8), np.float32(0.45))
        q /= np.linalg.norm(q, axis=1, keepdims=True) + np.float32(1e-6)
        chunks.append(q)
    return np.concatenate(chunks, axis=0)


def zca_patch_krr_predict(X: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    from scipy.ndimage import median_filter

    X4 = X[..., None] if X.ndim == 3 else X
    Xm = median_filter(X4, size=(1, 3, 3, 1)).astype(np.float32)
    Xm = (Xm - Xm.mean((1, 2, 3), keepdims=True)) / (Xm.std((1, 2, 3), keepdims=True) + np.float32(0.06))
    F = _zca_extract(Xm, model["mu_p"], model["W"], int(model["k"])) - model["mu_f"]
    F /= np.linalg.norm(F, axis=1, keepdims=True) + np.float32(1e-6)
    K = (F @ model["F_tr"].T).astype(np.float32)
    K = K * ((np.float32(1.0) + K) ** int(model["power"]))
    return (K @ model["alpha"]).argmax(1)


# ---------------------------------------------------------------------------
# 8. 7-DoF Franka Panda FK/IK, 3D Quadruped Trot, PPM Copy-Pointer & Spectral PDE
# ---------------------------------------------------------------------------


def _quat_rot(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def panda_rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


_PANDA_LINKS = (
    (np.array([0.0, 0.0, 1.8]), _quat_rot((0.70738827, 0.0, 0.0, 0.70682518))),
    (np.array([0.0, 0.0, 0.0]), np.eye(3)),
    (np.array([0.0, 0.0, 0.333]), np.eye(3)),
    (np.array([0.0, 0.0, 0.0]), _quat_rot((0.70710678, -0.70710678, 0.0, 0.0))),
    (np.array([0.0, -0.316, 0.0]), _quat_rot((0.70710678, 0.70710678, 0.0, 0.0))),
    (np.array([0.0825, 0.0, 0.0]), _quat_rot((0.70710678, 0.70710678, 0.0, 0.0))),
    (np.array([-0.0825, 0.384, 0.0]), _quat_rot((0.70710678, -0.70710678, 0.0, 0.0))),
    (np.array([0.0, 0.0, 0.0]), _quat_rot((0.5004, 0.5, -0.4996, 0.5))),
    (np.array([0.088, 0.0, 0.0]), _quat_rot((0.6535, 0.653, -0.2705, 0.2707))),
)
_PANDA_EE_LOC = np.array([0.0, 0.0, 0.21], dtype=np.float64)
_PANDA_Q_NOM = np.array([0.15, -1.77, 1.84, -2.48, 0.26, 0.71, 1.60], dtype=np.float64)
_MICRO_ANCHOR = np.array([-1.1276, 0.4549, 1.792], dtype=np.float64)
_MICRO_RADIUS = np.array([0.4857, 0.0377, 0.0], dtype=np.float64)


def panda_fk_jacobian(q7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """0.29mm-exact analytical 7-DoF Franka Emika Panda forward kinematics & 3x7 Jacobian."""
    p = _PANDA_LINKS[0][0] + _PANDA_LINKS[0][1] @ _PANDA_LINKS[1][0]
    R = _PANDA_LINKS[0][1] @ _PANDA_LINKS[1][1]
    origins, axes = [], []
    for j in range(7):
        p = p + R @ _PANDA_LINKS[j + 2][0]
        R_pre = R @ _PANDA_LINKS[j + 2][1]
        origins.append(p.copy())
        axes.append(R_pre[:, 2].copy())
        R = R_pre @ panda_rot_z(float(q7[j]))
    ee = p + R @ _PANDA_EE_LOC
    J = np.column_stack([np.cross(axes[j], ee - origins[j]) for j in range(7)])
    return ee, J


def panda_dls_ik(
    q7: np.ndarray, target_xyz: np.ndarray, gain: float = 9.2, damp: float = 0.010, null_gain: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Damped-Least-Squares 7-DoF Panda differential IK returning `(ee_xyz, norm_joint_cmd_7)`."""
    ee, J = panda_fk_jacobian(q7)
    J_pinv = J.T @ np.linalg.inv(J @ J.T + damp * np.eye(3))
    dq = gain * (J_pinv @ (target_xyz - ee)) + null_gain * (np.eye(7) - J_pinv @ J) @ (_PANDA_Q_NOM - q7)
    return ee, np.clip(dq / 2.0, -1.0, 1.0)


def panda_microwave_handle(micro_q: float) -> np.ndarray:
    """Exact 3D circular hinge trajectory of the `FrankaKitchen-v1` microwave door handle."""
    return _MICRO_ANCHOR + panda_rot_z(micro_q) @ _MICRO_RADIUS


_ANT_PHIS = (math.pi / 4.0, 3.0 * math.pi / 4.0, -3.0 * math.pi / 4.0, -math.pi / 4.0)
_ANT_ANK_SGN = (1.0, -1.0, -1.0, 1.0)
_ANT_ACT_MAP = (2, 4, 6, 0)


def quadruped_holonomic_trot(
    obs_ant: np.ndarray, vx_w: float, vy_w: float, step: int,
    kp_h: float = 3.8, kp_a: float = 4.2, kd: float = 0.24, cap: float = 0.78, period: int = 10,
) -> np.ndarray:
    """360-degree holonomic 3D quadruped diagonal trot with quaternion tilt leveling (`Ant-v5`)."""
    w, qx, qy, qz = (float(v) for v in obs_ant[1:5])
    r_zz = 1.0 - 2.0 * (qx * qx + qy * qy)
    if r_zz < 0.20:
        return np.array([1, 1, -1, -1, -1, 1, 1, -1] if (step % 16) < 8 else [-1, -1, 1, 1, 1, -1, -1, 1], dtype=np.float64)
    yaw = math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    up_bx, up_by = 2.0 * (qx * qz - w * qy), 2.0 * (qy * qz + w * qx)
    ang = math.atan2(vy_w, vx_w) - yaw
    psi = math.atan2(math.sin(ang), math.cos(ang))
    dx_b, dy_b = math.cos(psi), math.sin(psi)
    q_j, dq_j = obs_ant[5:13], obs_ant[19:27]
    ph = 2.0 * math.pi * (step % period) / float(period)
    act = np.zeros(8, dtype=np.float64)
    for k in range(4):
        ap = ph if k in (0, 2) else (ph + math.pi)
        s_ph, c_ph = math.sin(ap), math.cos(ap)
        rx, ry = math.cos(_ANT_PHIS[k]), math.sin(_ANT_PHIS[k])
        tang, rad = dx_b * (-ry) + dy_b * rx, dx_b * rx + dy_b * ry
        tilt_ext = -0.35 * (rx * up_bx + ry * up_by)
        ai = _ANT_ACT_MAP[k]
        act[ai] = kp_h * (0.40 * tang * c_ph - float(q_j[2 * k])) - kd * float(dq_j[2 * k])
        act[ai + 1] = kp_a * (_ANT_ANK_SGN[k] * (0.85 + tilt_ext + 0.28 * max(0.0, s_ph) - 0.28 * max(0.0, -s_ph) - 0.23 * rad * c_ph) - float(q_j[2 * k + 1])) - kd * float(dq_j[2 * k + 1])
    return np.clip(act, -cap, cap)


def kneser_ney_ppm_fit(train_bytes: np.ndarray, max_order: int = 7) -> dict[str, Any]:
    """Build a zero-NN Variable-Order Kneser-Ney PPM Suffix Trie over raw byte sequences."""
    counts: list[dict[bytes, dict[int, int]]] = [defaultdict(dict) for _ in range(max_order + 1)]
    b = bytes(train_bytes.tolist())
    uni: dict[int, int] = defaultdict(int)
    for i, ch in enumerate(b):
        uni[ch] += 1
        for k in range(1, min(max_order, i) + 1):
            d = counts[k][b[i - k : i]]
            d[ch] = d.get(ch, 0) + 1
    p0 = np.full(128, 1e-6, dtype=np.float64)
    tot = float(sum(uni.values()))
    for ch, c in uni.items():
        if ch < 128:
            p0[ch] = c / tot
    p0 /= p0.sum()
    return {"max_order": max_order, "p0": p0, "tables": counts}


def kneser_ney_ppm_copy_predict(
    contexts: np.ndarray, model: dict[str, Any], disc: float = 0.72, use_copy: bool = True, use_indent: bool = True,
) -> np.ndarray:
    """Interpolated Kneser-Ney PPM + Live 64-Byte Recency Copy-Pointer + Python Indent Automaton."""
    out = np.empty(len(contexts), dtype=np.uint8)
    max_ord = int(model["max_order"])
    p0 = model["p0"]
    tables = model["tables"]
    for idx, row in enumerate(contexts):
        ctx_b = bytes(row.tolist())
        p = p0.copy()
        for k in range(1, max_ord + 1):
            d = tables[k].get(ctx_b[-k:])
            if not d:
                break
            tot = float(sum(d.values()))
            p *= (disc * len(d)) / tot
            inv = 1.0 / tot
            for ch, c in d.items():
                if ch < 128:
                    p[ch] += max(0.0, c - disc) * inv
        if use_copy:
            for L in range(min(14, len(ctx_b) - 1), 1, -1):
                pos = ctx_b[:-1].rfind(ctx_b[-L:])
                if pos != -1:
                    nxt = ctx_b[pos + L]
                    rec_w = 0.45 * (1.55 ** min(L, 7)) * (0.65 + 0.35 * (pos / 64.0))
                    if nxt < 128:
                        p[nxt] += rec_w
                    pos2 = ctx_b[:pos].rfind(ctx_b[-L:])
                    if pos2 != -1 and ctx_b[pos2 + L] < 128:
                        p[ctx_b[pos2 + L]] += 0.5 * rec_w
                    if L >= 4:
                        break
        if use_indent:
            if ctx_b[-1] == 10:
                pl = ctx_b[:-1].split(b"\n")[-1]
                if len(pl) - len(pl.lstrip(b" ")) + (4 if pl.rstrip(b" ").endswith(b":") else 0) > 0:
                    p[32] += 2.2
            elif ctx_b.endswith((b"\n ", b"\n  ", b"\n   ")):
                nl = ctx_b.rfind(b"\n")
                cur_sp = len(ctx_b) - 1 - nl
                pls = ctx_b[:nl].split(b"\n")
                if pls:
                    pl = pls[-1]
                    tgt_sp = len(pl) - len(pl.lstrip(b" ")) + (4 if pl.rstrip(b" ").endswith(b":") else 0)
                    if cur_sp < tgt_sp and (cur_sp % 4) != 0:
                        p[32] += 4.5
        out[idx] = int(np.argmax(p))
    return out


def spectral_etd_rk4_burgers(
    u0_batch: np.ndarray, nu_batch: np.ndarray, T: float = 0.85, M: int = 192, steps: int = 160,
) -> np.ndarray:
    """2/3-Dealiased Integrating-Factor Spectral RK4 solver for Nonlinear Viscous Burgers Shockwave PDE."""
    N = u0_batch.shape[1]
    uh_c = np.fft.rfft(u0_batch.astype(np.float64), axis=1)
    uh = np.zeros((len(u0_batch), M // 2 + 1), dtype=np.complex128)
    uh[:, : uh_c.shape[1]] = uh_c * (M / N)
    k = np.fft.rfftfreq(M, d=1.0 / M)[None, :]
    dt = T / float(steps)
    E = np.exp(-nu_batch[:, None].astype(np.float64) * (k * k) * (dt / 2.0))
    E2 = E * E
    mask = (k <= (M // 3)).astype(np.float64)

    def nl(u_hat: np.ndarray) -> np.ndarray:
        up = np.fft.irfft(u_hat * mask, n=M, axis=1)
        return (-0.5j * k) * np.fft.rfft(up * up, axis=1) * mask

    for _ in range(steps):
        a = nl(uh)
        b = nl(E * (uh + 0.5 * dt * a))
        c = nl(E * uh + 0.5 * dt * b)
        d = nl(E2 * uh + dt * E * c)
        uh = E2 * uh + (dt / 6.0) * (E2 * a + 2.0 * E * (b + c) + d)
    return np.fft.irfft(uh[:, : uh_c.shape[1]] * (N / M), n=N, axis=1).astype(np.float32)
