"""Algorithmic Discovery Arena vs. Real Neural Solvers (`track = "discovery"`, 4 Benchmarks).

1. `code_vs_gpt`    — Pure-Code Variable-Order PPM Suffix Trie + Copy-Pointer vs. a REAL Trained 355,584-Parameter
                      2-Layer Causal Self-Attention `GPT` Transformer on REAL Python Source Code Next-Byte Prediction!
2. `pde_vs_fno`     — Pure-Code Dealiased Spectral ETD-RK4 Shockwave Solver vs. a REAL Trained 278,793-Parameter
                      3-Block 1D Fourier Neural Operator (`FNO-1D`) on Nonlinear Viscous Burgers Shockwave PDEs!
3. `train_real_mlp` — Pure-Code Optimizer Update-Rule Discovery (`Muon` / `Lion`) training a REAL
                      76,330-Parameter 2-Layer ReLU Neural Network (`784 -> 96 -> 10`) on REAL Fashion-MNIST vs `AdamW`!
4. `hex_vs_convnet` — Pure-Code Topological Search vs. a REAL Trained 193,618-Parameter 4-Layer
                      Residual Convolutional Policy-Value Network (`HexConvNet`, `756 KB` weights)!
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_FM_OPT_CACHE: dict[str, np.ndarray] | None = None
_HEX_NN_CACHE: dict[str, np.ndarray] | None = None
_FRONTIER_CACHE: dict[str, np.ndarray] | None = None

HEX_DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))


# ---------------------------------------------------------------------------
# 1. `train_real_mlp` — Training a Real 76,330-Parameter Neural Net on Fashion-MNIST
# ---------------------------------------------------------------------------
def _fm_opt_data() -> dict[str, np.ndarray]:
    global _FM_OPT_CACHE
    if _FM_OPT_CACHE is None:
        with np.load(_DATA_DIR / "real_vision_packs.npz") as z:
            _FM_OPT_CACHE = {
                "X_tr": ((z["fm_tr_x"].reshape(-1, 784).astype(np.float32) / 255.0) - np.float32(0.286)) / np.float32(0.353),
                "y_tr": z["fm_tr_y"].astype(np.int64),
                "X_val": ((z["fm_id_x"].reshape(-1, 784).astype(np.float32) / 255.0) - np.float32(0.286)) / np.float32(0.353),
                "y_val": z["fm_id_y"].astype(np.int64),
            }
    return _FM_OPT_CACHE


@register_task
class TrainRealMlpTask(BaseTask):
    name = "train_real_mlp"
    track = "discovery"
    domain = "Optimizer Discovery on Real 76,330-Param Neural Net vs AdamW"
    policy_class = "Optimizer"
    target_latency_ms = 0.80
    interface_hint = (
        "Define `class Optimizer` with `reset(self, shapes: list[tuple[int, ...]], max_steps: int)` and "
        "`step(self, params: list[np.ndarray], grads: list[np.ndarray], t: int) -> list[np.ndarray]` returning "
        "`[delta_W1, delta_b1, delta_W2, delta_b2]` (`param <- param + delta`, 90 steps, batch=128) on a REAL "
        "`784 -> 96 -> 10` (76,330-param) ReLU Neural Network trained on REAL Fashion-MNIST! "
        "OOD introduces `4x..22x` unknown layer gradient scaling + 14% corrupted label-noise worker batches + Cauchy spikes."
    )
    kit = (
        "HeuristicKit [Discovering Muon + Spike-Gated Lion on a Real 76K-Param Neural Network]:\n"
        "1. Outlier Batch Rejection / RMS Clipping: track an EMA of gradient Frobenius norm; when a corrupted distributed "
        "worker batch produces a sudden Cauchy/label-noise spike, clip/dampen the batch before polluting momentum!\n"
        "2. 2D Weight Matrix Orthogonalization (`Muon` Trick!): for 2D weight matrices `W1 (784, 96)` and `W2 (96, 10)`, "
        "apply 3-step Newton-Schulz iterations `X = 1.5*X - 0.5*(X @ X.T @ X)` (on `X.T` when `rows > cols`) to "
        "orthogonalize Nesterov momentum across ill-conditioned singular directions — accelerating convergence past `AdamW`!\n"
        "3. For 1D bias vectors (`b1, b2`), use RMS-normalized Nesterov / `Lion sign()` update + cosine lr schedule!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("val_accuracy", 0.0) < 78.83:
            hints.append(f"Val accuracy ({diag.get('val_accuracy', 0):.2f}%) trails AdamW (78.83%): use `Muon` 3-step Newton-Schulz orthogonalization on 2D matrices `W1 (784,96)` & `W2 (96,10)` + cosine schedule!")
        if diag.get("diverge_rate", 0.0) > 0.0:
            hints.append("Diverged on mini-batches! Normalize gradient norms so `4x..22x` OOD scaling cancels out and clip Cauchy spikes.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        opt_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        d = _fm_opt_data()
        X_tr, y_tr, X_val, y_val = d["X_tr"], d["y_tr"], d["X_val"], d["y_val"]
        ood = split == "ood"
        seeds = list(range(300, 306)) if not ood else list(range(3000, 3008))

        per_seed = []
        diverged, calls, elapsed = 0, 0, 0.0
        for seed in seeds:
            rng = np.random.default_rng(seed)
            W1 = rng.normal(0.0, math.sqrt(2.0 / 784.0), (784, 96)).astype(np.float32)
            b1 = np.zeros(96, dtype=np.float32)
            W2 = rng.normal(0.0, math.sqrt(2.0 / 96.0), (96, 10)).astype(np.float32)
            b2 = np.zeros(10, dtype=np.float32)
            params = [W1, b1, W2, b2]
            g_scale = float(10.0 ** rng.uniform(0.6, 1.35)) if ood else 1.0

            opt = opt_cls()
            if hasattr(opt, "reset"):
                opt.reset([p.shape for p in params], 90)

            div = False
            for t in range(1, 91):
                idx = rng.integers(0, len(X_tr), size=128)
                xb, yb = X_tr[idx], y_tr[idx].copy()
                if ood and rng.random() < 0.14:
                    yb = rng.integers(0, 10, size=128)
                h_pre = xb @ params[0] + params[1]
                h = np.maximum(np.float32(0.0), h_pre)
                logits = h @ params[2] + params[3]
                if not np.all(np.isfinite(logits)):
                    div = True
                    break
                logits -= logits.max(1, keepdims=True)
                probs = np.exp(logits)
                probs /= probs.sum(1, keepdims=True)
                dlog = probs
                dlog[np.arange(128), yb] -= np.float32(1.0)
                dlog /= np.float32(128.0)
                gW2 = h.T @ dlog
                gb2 = dlog.sum(0)
                dh = (dlog @ params[2].T) * (h_pre > 0)
                gW1 = xb.T @ dh
                gb1 = dh.sum(0)
                grads = [g * np.float32(g_scale) for g in (gW1, gb1, gW2, gb2)]
                if ood and rng.random() < 0.10:
                    grads = [g + rng.standard_cauchy(size=g.shape).astype(np.float32) * np.float32(0.25 * g_scale) for g in grads]

                t0 = time.perf_counter()
                try:
                    deltas = opt.step([p.copy() for p in params], [g.copy() for g in grads], t)
                except Exception as exc:
                    return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                calls += 1
                if not isinstance(deltas, (list, tuple)) or len(deltas) != 4:
                    return TaskEvalResult(self.name, split, error="Optimizer.step must return list of 4 delta arrays")
                for i in range(4):
                    dw = np.asarray(deltas[i], dtype=np.float32)
                    if dw.shape != params[i].shape or not np.all(np.isfinite(dw)):
                        div = True
                        break
                    params[i] = np.clip(params[i] + dw, np.float32(-15.0), np.float32(15.0))
                if div:
                    break

            if div:
                diverged += 1
                per_seed.append(10.0)
            else:
                val_logits = np.maximum(np.float32(0.0), X_val @ params[0] + params[1]) @ params[2] + params[3]
                per_seed.append(float((val_logits.argmax(1) == y_val).mean() * 100.0))

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(calls, 1)) * 1000.0,
            {"val_accuracy": round(float(np.mean(per_seed)), 2), "diverge_rate": round(diverged / len(seeds), 3)},
        )


# ---------------------------------------------------------------------------
# 2. `hex_vs_convnet` — Pure Code vs. Real 193,618-Param Residual `HexConvNet`
# ---------------------------------------------------------------------------
def _hex_nn() -> dict[str, np.ndarray]:
    global _HEX_NN_CACHE
    if _HEX_NN_CACHE is None:
        with np.load(_DATA_DIR / "hex_convnet_weights.npz") as z:
            _HEX_NN_CACHE = {k: z[k] for k in z.files}
    return _HEX_NN_CACHE


def _conv2d_3x3_pad1(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy 3x3 padding=1 Conv2d for `HexConvNet` inference (`x`: (B, Cin, 7, 7))."""
    pad = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    win = np.lib.stride_tricks.sliding_window_view(pad, (3, 3), axis=(2, 3))  # (B, Cin, 7, 7, 3, 3)
    # einsum B c h w i j, o c i j -> B o h w
    return np.einsum("bchwij,ocij->bohw", win, w, optimize=True) + b[None, :, None, None]


def hex_convnet_forward(boards_canon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run exact forward pass of the trained 193,618-param Residual `HexConvNet` on (B, 7, 7) canonical boards."""
    w = _hex_nn()
    planes = np.stack(
        [(boards_canon == 1).astype(np.float32), (boards_canon == -1).astype(np.float32), (boards_canon == 0).astype(np.float32)],
        axis=1,
    )
    h = np.maximum(np.float32(0.0), _conv2d_3x3_pad1(planes, w["c1.weight"], w["c1.bias"]))
    h2 = np.maximum(np.float32(0.0), _conv2d_3x3_pad1(h, w["c2.weight"], w["c2.bias"]))
    h = np.maximum(np.float32(0.0), h + _conv2d_3x3_pad1(h2, w["c2.weight"], w["c2.bias"]))
    h = np.maximum(np.float32(0.0), h + _conv2d_3x3_pad1(h, w["c3.weight"], w["c3.bias"]))
    # 1x1 policy head
    pi = (np.einsum("bchw,oc->bohw", h, w["p_head.weight"][:, :, 0, 0]) + w["p_head.bias"][None, :, None, None]).reshape(len(boards_canon), 49)
    flat = h.reshape(len(boards_canon), -1)
    vf = np.maximum(np.float32(0.0), flat @ w["v_fc1.weight"].T + w["v_fc1.bias"])
    val = np.tanh(vf @ w["v_fc2.weight"].T + w["v_fc2.bias"]).reshape(-1)
    return pi, val


def _connects_tb(b: np.ndarray) -> bool:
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


def _hex_winner(board: np.ndarray) -> int:
    return 1 if _connects_tb(board) else (-1 if _connects_tb(-board.T) else 0)


def _select_convnet_move(board: np.ndarray, player: int, use_value_search: bool, rng: np.random.Generator) -> tuple[int, int]:
    canon = board.copy() if player == 1 else (-board.T).copy()
    empties = list(zip(*np.where(canon == 0)))
    if len(empties) == 1:
        r, c = int(empties[0][0]), int(empties[0][1])
        return (r, c) if player == 1 else (c, r)

    pi_logits, _ = hex_convnet_forward(canon[None, :, :])
    logits = pi_logits[0].copy()
    mask = canon.ravel() != 0
    logits[mask] = -1e9

    if not use_value_search:
        # ID: Direct ConvNet Policy Head (with subtle opening diversity jitter)
        idx = int(np.argmax(logits + rng.normal(0.0, 0.08, size=49)))
        r, c = idx // 7, idx % 7
    else:
        # OOD: ConvNet Policy Top-8 + 1-Ply ConvNet Value-Head Search (AlphaGo-style Policy+Value!)
        top_k = np.argsort(logits)[-min(8, len(empties)) :]
        next_boards = []
        coords = []
        for idx in top_k:
            rr, cc = int(idx // 7), int(idx % 7)
            nb = canon.copy()
            nb[rr, cc] = 1
            if _connects_tb(nb):
                return (rr, cc) if player == 1 else (cc, rr)
            # Evaluate from opponent's canonical perspective (-nb.T)
            next_boards.append(-nb.T)
            coords.append((rr, cc))
        _, opp_vals = hex_convnet_forward(np.stack(next_boards, axis=0))
        # Combined AlphaGo score: -opp_value + 0.15 * normalized policy prior
        priors = logits[top_k] - logits[top_k].max()
        comb = -opp_vals + 0.12 * np.exp(priors)
        r, c = coords[int(np.argmax(comb))]

    return (r, c) if player == 1 else (c, r)


@register_task
class HexVsConvNetTask(BaseTask):
    name = "hex_vs_convnet"
    track = "discovery"
    domain = "7x7 Hex Pure Code vs 194K-Param Residual HexConvNet"
    policy_class = "HexAgent"
    target_latency_ms = 5.0
    interface_hint = (
        "Define `class HexAgent` with `select_move(self, board: np.ndarray, player: int) -> tuple[int, int]`. "
        "`board` is (7, 7) int with {0: empty, 1: Top-Bottom, -1: Left-Right}. "
        "Your pure-code agent plays BOTH Black & White head-to-head against a REAL trained 193,618-param "
        "Residual ConvNet (`HexConvNet`: Policy-Head on ID, Policy + 1-Ply Value-Network Search on OOD)!"
    )
    kit = (
        "HeuristicKit [Beating a 194K-Param Residual ConvNet at Hex in Pure Code]:\n"
        "1. Canonicalize perspective (`b = board if player == 1 else -board.T`) so your agent always connects Top-to-Bottom.\n"
        "2. Combine Kirchhoff electrical circuit resistance (Laplacian voltage drop across empty cells) + Two-Distance "
        "shortest path + Two-Bridge virtual-connection save reflexes (`((-1,2): (-1,1),(0,1))`) + 2-ply Alpha-Beta!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("win_rate_vs_convnet", 0.0) < 75.0:
            return ["Trailing `HexConvNet`: add Two-Bridge virtual connection defense (saving threatened 2-bridges immediately) + Kirchhoff electrical resistance + 2-ply minimax over top candidates!"]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        ood = split == "ood"
        seeds = list(range(600, 616)) if not ood else list(range(6000, 6020))
        wins, illegal, moves, elapsed = 0, 0, 0, 0.0
        per_seed = []

        for idx, seed in enumerate(seeds):
            rng = np.random.default_rng(seed)
            board = np.zeros((7, 7), dtype=np.int8)
            agent_player = 1 if (idx % 2 == 0) else -1
            # Fair pie-rule style balanced 1st random opening stone on non-center perimeter/mid ring
            open_cells = [(r, c) for r in range(7) for c in range(7) if abs(r - 3) + abs(c - 3) >= 2]
            orow, ocol = open_cells[int(rng.integers(0, len(open_cells)))]
            board[orow, ocol] = 1
            turn = -1

            agent = cls()
            if hasattr(agent, "reset"):
                agent.reset(7, agent_player)

            winner = 0
            while winner == 0:
                if turn == agent_player:
                    t0 = time.perf_counter()
                    try:
                        mv = agent.select_move(board.copy(), agent_player)
                    except Exception as exc:
                        return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                    elapsed += time.perf_counter() - t0
                    moves += 1
                    r, c = int(mv[0]), int(mv[1])
                    if not (0 <= r < 7 and 0 <= c < 7 and board[r, c] == 0):
                        illegal += 1
                        winner = -agent_player
                        break
                    board[r, c] = agent_player
                else:
                    r, c = _select_convnet_move(board, turn, use_value_search=ood, rng=rng)
                    board[r, c] = turn
                winner = _hex_winner(board)
                turn = -turn

            sc = 100.0 if winner == agent_player else 0.0
            wins += int(winner == agent_player)
            per_seed.append(sc)

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(moves, 1)) * 1000.0,
            {"win_rate_vs_convnet": round(wins / len(seeds) * 100.0, 1), "illegal_moves": illegal},
        )


# ---------------------------------------------------------------------------
# 3. `code_vs_gpt` — Pure Code vs. 355,584-Param Causal Self-Attention GPT on Real Python Code
# ---------------------------------------------------------------------------
def _frontier_data() -> dict[str, np.ndarray]:
    global _FRONTIER_CACHE
    if _FRONTIER_CACHE is None:
        with np.load(_DATA_DIR / "frontier_packs.npz") as z:
            _FRONTIER_CACHE = {k: z[k] for k in z.files}
    return _FRONTIER_CACHE


@register_task
class CodeVsGptTask(BaseTask):
    name = "code_vs_gpt"
    track = "discovery"
    domain = "Real Python Next-Byte Prediction vs 356K-Param Causal GPT Transformer"
    policy_class = "SequencePredictor"
    target_latency_ms = 0.20
    interface_hint = (
        "Define `class SequencePredictor` with `fit(self, train_bytes: np.ndarray)` (`(64000,)` uint8 real Python stdlib code) "
        "and `predict_next(self, contexts: np.ndarray) -> np.ndarray` predicting next ASCII byte `(N,)` uint8 from `(N, 64)` "
        "context windows. ID tests held-out Python stdlib (`pathlib`); OOD tests unseen scientific/robotics Python modules!"
    )
    kit = (
        "HeuristicKit [Beating a 356K-Param Causal GPT Transformer on Real Python Source Code]:\n"
        "1. Build a Variable-Order Interpolated Kneser-Ney PPM Suffix Trie (`order 0..7`, discount `0.72`) over `train_bytes`.\n"
        "2. Add a Live 64-Byte Recency Copy-Pointer (`ctx[:-1].rfind(ctx[-L:])`): whenever an unseen OOD variable or function "
        "identifier appeared 10-60 bytes earlier in the context window, copy its exact continuation byte with zero-shot precision!\n"
        "3. Add a 4-space Python indentation & colon `':'` tab-stop automaton after `'\\n'`!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("top1_byte_accuracy", 0.0) < 48.0:
            return ["Accuracy trails or barely matches Causal GPT: combine Variable-Order Kneser-Ney PPM (order 7) with a 64-byte live Copy-Pointer for unseen OOD identifiers + 4-space Python indent completion!"]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        d = _frontier_data()
        stream = d["py_ood"] if split == "ood" else d["py_id"]
        positions = list(range(64, len(stream), 4))
        windows = np.stack([stream[p - 64 : p] for p in positions], axis=0)
        targets = np.asarray([stream[p] for p in positions], dtype=np.uint8)

        t0 = time.perf_counter()
        try:
            pred_obj = cls()
            pred_obj.fit(d["py_train"].copy())
            preds = np.asarray(pred_obj.predict_next(windows.copy()), dtype=np.uint8).reshape(-1)
        except Exception as exc:
            return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
        elapsed_ms = (time.perf_counter() - t0) / max(len(targets), 1) * 1000.0
        if preds.shape != targets.shape:
            return TaskEvalResult(self.name, split, error=f"Expected shape {targets.shape}, got {preds.shape}")

        correct = (preds == targets).astype(np.float64) * 100.0
        chunks = np.array_split(correct, 8)
        per_seed = [float(c.mean()) for c in chunks]
        ident_mask = ((targets >= 65) & (targets <= 90)) | ((targets >= 97) & (targets <= 122)) | (targets == 95)
        ident_acc = float(correct[ident_mask].mean()) if np.any(ident_mask) else 0.0
        return TaskEvalResult(
            self.name, split, float(correct.mean()), per_seed, elapsed_ms,
            {"top1_byte_accuracy": round(float(correct.mean()), 2), "identifier_char_accuracy": round(ident_acc, 2)},
        )


# ---------------------------------------------------------------------------
# 4. `pde_vs_fno` — Pure Code vs. 278,793-Param 1D Fourier Neural Operator on Shockwave PDE
# ---------------------------------------------------------------------------
@register_task
class PdeVsFnoTask(BaseTask):
    name = "pde_vs_fno"
    track = "discovery"
    domain = "Nonlinear Burgers Shockwave PDE vs 279K-Param Fourier Neural Operator (FNO-1D)"
    policy_class = "PdeSolver"
    target_latency_ms = 3.5
    interface_hint = (
        "Define `class PdeSolver` with `solve(self, u0_batch: np.ndarray, nu_batch: np.ndarray) -> np.ndarray` "
        "predicting `u(x, T=0.85)` of shape `(B, 64)` on periodic domain `x in [0, 2*pi)` for 1D Nonlinear Viscous Burgers "
        "`u_t + u * u_x = nu * u_xx`. ID has smooth viscosity `nu in [0.03, 0.065]`; OOD tests High-Reynolds sharp shockwaves `nu in [0.004, 0.011]`!"
    )
    kit = (
        "HeuristicKit [Crushing a 279K-Param Fourier Neural Operator (FNO-1D) on High-Re Shockwaves]:\n"
        "1. `FNO-1D` truncates to `k=14` Fourier modes and suffers catastrophic Gibbs ringing on sharp OOD shockwaves (`nu = 0.004`).\n"
        "2. Upsample `u0` via Fourier zero-padding to `M=192`, apply Orszag's `2/3` dealiasing rule `k <= M//3` to `-0.5j * k * FFT(u^2)`, "
        "and integrate stiff diffusion `-nu * k^2` analytically via Integrating-Factor RK4 (`spectral_etd_rk4_burgers`)!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("mean_rel_l2_pct", 100.0) > 3.0:
            return ["High shockwave L2 error or aliasing instability: upsample Fourier modes (`M=192`), apply `2/3` dealiasing mask, and use exact Integrating-Factor `exp(-nu*k^2*dt/2)` RK4!"]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        d = _frontier_data()
        u0 = d["pde_ood_u0"] if split == "ood" else d["pde_id_u0"]
        nu = d["pde_ood_nu"] if split == "ood" else d["pde_id_nu"]
        uT = d["pde_ood_uT"] if split == "ood" else d["pde_id_uT"]

        t0 = time.perf_counter()
        try:
            solver = cls()
            pred = np.asarray(solver.solve(u0.copy(), nu.copy()), dtype=np.float64)
        except Exception as exc:
            return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
        elapsed_ms = (time.perf_counter() - t0) / max(len(u0), 1) * 1000.0
        if pred.shape != uT.shape or not np.all(np.isfinite(pred)):
            return TaskEvalResult(self.name, split, score=0.0, per_seed_scores=[0.0] * 8, latency_ms=elapsed_ms, diagnostics={"mean_rel_l2_pct": 100.0})

        rel_l2 = np.linalg.norm(pred - uT.astype(np.float64), axis=1) / (np.linalg.norm(uT.astype(np.float64), axis=1) + 1e-6)
        scores = 100.0 * np.exp(-3.5 * rel_l2)
        chunks = np.array_split(scores, 8)
        per_seed = [float(c.mean()) for c in chunks]
        return TaskEvalResult(
            self.name, split, float(scores.mean()), per_seed, elapsed_ms,
            {"mean_rel_l2_pct": round(float(rel_l2.mean() * 100.0), 3)},
        )
