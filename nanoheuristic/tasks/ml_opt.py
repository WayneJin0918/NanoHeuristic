"""Mysterious Optimizer & ML Settings Track (`track = "ml_opt"`, 4 Tasks).

Explores why the simplest mathematical code heuristics (Lion `sign` momentum, Muon Newton-Schulz
matrix orthogonalization, RankGauss quantile invariance, Hampel-FFT ridge, Discounted LinUCB)
dominate naive baselines under distribution shifts & heavy-tailed noise — with ZERO neural nets:
1. `opt_mystery`   — Non-convex ravine & ill-conditioned 2D matrix optimizer rule discovery
2. `ml_tabular`    — Zero-GD tabular classification with NaNs, XOR interactions & 20-sigma OOD outliers
3. `ml_timeseries` — Multi-seasonal forecasting under OOD sensor spikes & regime level shifts
4. `ml_bandit`     — Non-stationary contextual bandit decision-making under drifting OOD rewards
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

# ---------------------------------------------------------------------------
# 1. opt_mystery ("优化器的神秘优化" — Optimizer Update-Rule Discovery)
# ---------------------------------------------------------------------------


def _make_opt_problem(seed: int, kind: int, ood: bool) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    scale = float(10.0 ** rng.uniform(-1.3, 1.4)) if ood else 1.0

    if kind == 0:
        # Ill-conditioned 2D Matrix Sensing / Preconditioned Matrix Objective (kappa ~ 350)
        s_left = np.geomspace(1.0, 18.0, 8)
        s_right = np.geomspace(1.0, 16.0, 8)
        u, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        v, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        A = u @ np.diag(s_left)
        B = np.diag(s_right) @ v
        W_star = rng.normal(0.0, 0.6, size=(8, 8))
        Y = A @ W_star @ B
        w0 = rng.normal(0.0, 1.2, size=(8, 8))

        def fn(W: np.ndarray) -> tuple[float, np.ndarray]:
            diff = A @ W @ B - Y
            loss = 0.5 * float(np.sum(diff * diff)) / 64.0
            grad = (A.T @ diff @ B.T) / 64.0
            return loss, grad

        return {"w0": w0, "fn": fn, "scale": scale, "target_drop": 7.5}

    if kind == 1:
        # Curved Non-Convex Rosenbrock Valley (12-D)
        w0 = rng.uniform(-1.4, 1.4, size=(12,))

        def fn(w: np.ndarray) -> tuple[float, np.ndarray]:
            d1 = w[1:] - w[:-1] ** 2
            d2 = 1.0 - w[:-1]
            loss = float(np.sum(35.0 * d1 * d1 + d2 * d2)) / 12.0 + 0.05 * float((1.0 - w[-1]) ** 2)
            g = np.zeros_like(w)
            g[:-1] += (-140.0 * w[:-1] * d1 - 2.0 * d2) / 12.0
            g[1:] += (70.0 * d1) / 12.0
            g[-1] += -0.10 * (1.0 - w[-1])
            return loss, g

        return {"w0": w0, "fn": fn, "scale": scale, "target_drop": 5.2}

    # Quartic Saddle-Plateau + Anisotropic Well (2D matrix 6x6)
    w_star = rng.uniform(-1.1, 1.1, size=(6, 6))
    cond = np.geomspace(0.5, 45.0, 36).reshape(6, 6)
    w0 = w_star + rng.choice([-1.2, 1.2], size=(6, 6))

    def fn(W: np.ndarray) -> tuple[float, np.ndarray]:
        d = W - w_star
        loss = float(np.mean(0.5 * cond * d * d + 0.25 * (d**4)))
        grad = (cond * d + d**3) / 36.0
        return loss, grad

    return {"w0": w0, "fn": fn, "scale": scale, "target_drop": 7.0}


@register_task
class OptMysteryTask(BaseTask):
    name = "opt_mystery"
    track = "ml_opt"
    domain = "Mysterious ML Optimizer Discovery (Lion / Muon)"
    policy_class = "Optimizer"
    target_latency_ms = 0.20
    interface_hint = (
        "Define `class Optimizer` with `reset(self, shape: tuple[int, ...], max_steps: int)` and "
        "`step(self, grad: np.ndarray, t: int) -> np.ndarray` returning `delta_w` (`w <- w + delta_w`, 160 steps). "
        "Landscapes: ill-conditioned 2D matrix sensing, curved Rosenbrock ravines, saddle valleys; "
        "OOD adds 25x arbitrary gradient scaling + heavy-tailed outlier gradient spikes!"
    )
    kit = (
        "HeuristicKit [Mysterious ML Optimizer Heuristics — Zero-NN]:\n"
        "1. Scale Invariance & Spike Immunity: clip extreme gradient spikes via RMS/median norm, and normalize updates "
        "(`sign(c_t)` like Google's `Lion` or RMS-normalized Nesterov) so `0.05x..25x` OOD gradient scaling cancels out!\n"
        "2. 2D Matrix Orthogonalization (`Muon` Trick!): when `grad.ndim == 2`, apply 3-step Newton-Schulz polynomial "
        "`X = 1.5*X - 0.5*(X @ X.T @ X)` to equalize singular-value curvature across 350x ill-conditioned directions!\n"
        "3. Pair with smooth warmup + cosine step-size decay!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("diverge_rate", 0.0) > 0.05:
            hints.append("Optimizer diverged! Clip heavy-tailed gradient spikes and use scale-invariant updates (`sign` / RMS norm).")
        if diag.get("matrix_score", 0.0) < 75.0:
            hints.append("Slow on ill-conditioned 2D matrices: use `Muon`-style 3-step Newton-Schulz orthogonalization on 2D momentum!")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        opt_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        ood = split == "ood"
        seeds = list(range(500, 512)) if not ood else list(range(5000, 5015))
        per_seed, mat_scores = [], []
        diverged, calls, elapsed = 0, 0, 0.0

        for idx, seed in enumerate(seeds):
            kind = idx % 3
            prob = _make_opt_problem(seed, kind, ood=ood)
            rng = np.random.default_rng(seed + 99)
            w = prob["w0"].copy()
            fn, scale = prob["fn"], prob["scale"]
            l0, _ = fn(w)
            best_l = l0

            opt = opt_cls()
            if hasattr(opt, "reset"):
                opt.reset(w.shape, 160)

            div = False
            for t in range(160):
                loss, g = fn(w)
                best_l = min(best_l, loss)
                if not np.isfinite(loss) or loss > l0 * 1e6:
                    div = True
                    break
                # Noisy / spiked stochastic gradient observation
                g_obs = g * scale + rng.normal(0.0, 0.015 * scale * (float(np.linalg.norm(g)) / math.sqrt(g.size) + 1e-4), size=g.shape)
                if ood and rng.random() < 0.08:
                    g_obs += rng.standard_cauchy(size=g.shape) * scale * 0.45

                t0 = time.perf_counter()
                try:
                    dw = np.asarray(opt.step(g_obs.copy(), t), dtype=np.float64)
                except Exception as exc:
                    return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                calls += 1
                if dw.shape != w.shape or not np.all(np.isfinite(dw)):
                    div = True
                    break
                w = np.clip(w + dw, -50.0, 50.0)

            lf, _ = fn(w)
            if np.isfinite(lf):
                best_l = min(best_l, lf)
            log_drop = max(0.0, math.log((l0 + 1e-12) / (best_l + 1e-12)))
            sc = 0.0 if div else float(np.clip(log_drop / prob["target_drop"] * 100.0, 0.0, 100.0))
            per_seed.append(sc)
            if kind == 0:
                mat_scores.append(sc)
            diverged += int(div)

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(calls, 1)) * 1000.0,
            {
                "diverge_rate": round(diverged / len(seeds), 3),
                "matrix_score": round(float(np.mean(mat_scores)), 2),
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            },
        )


# ---------------------------------------------------------------------------
# 2. ml_tabular (Zero-GD Tabular ML under Missing NaNs, XOR & 20-Sigma Outliers)
# ---------------------------------------------------------------------------

_TAB_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _gen_tabular(seed: int, n: int, ood: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=(n, 14))
    # True latent decision rule: nonlinear interactions + thresholds on columns 0..6 (7..13 are distractors!)
    logit1 = 1.45 * (z[:, 0] * z[:, 1]) + 1.15 * np.tanh(1.5 * z[:, 2]) - 1.10 * (z[:, 3] > 0.25).astype(float) + 0.95 * z[:, 4]
    logit2 = -1.35 * (z[:, 1] * z[:, 5]) + 1.25 * np.abs(z[:, 0]) - 1.05 * z[:, 6] + 0.80 * (z[:, 2] * z[:, 4])
    scores = np.stack([np.zeros(n), logit1, logit2], axis=1) + rng.normal(0.0, 0.22, size=(n, 3))
    y = np.argmax(scores, axis=1).astype(np.int64)

    X = z.copy()
    # Monotonic heavy-tailed skew on observed tabular columns (stronger on OOD!)
    X[:, 0] = np.sign(X[:, 0]) * (np.abs(X[:, 0]) ** (1.9 if ood else 1.25))
    X[:, 2] = np.exp(0.65 * X[:, 2]) if ood else (X[:, 2] + 0.2 * X[:, 2] ** 3)
    X[:, 5] = X[:, 5] * (4.5 if ood else 1.2)
    if ood:
        # 7% wild 20-sigma outlier corruptions on distractor columns 7..13!
        out_m = rng.random(size=(n, 7)) < 0.07
        X[:, 7:] = np.where(out_m, rng.normal(0.0, 22.0, size=(n, 7)), X[:, 7:])
    # 5% missing NaNs
    nan_m = rng.random(size=X.shape) < 0.05
    X[nan_m] = np.nan
    return X, y


@register_task
class MLTabularTask(BaseTask):
    name = "ml_tabular"
    track = "ml_opt"
    domain = "Zero-GD Tabular ML (NaNs, XOR & Outliers)"
    policy_class = "TabularModel"
    target_latency_ms = 0.50
    interface_hint = (
        "Define `class TabularModel` with `fit(self, X_train, y_train)` and `predict(self, X) -> np.ndarray`. "
        "X is (N, 14) float64 with ~5% `NaN`s, nonlinear `x_i * x_j` interactions, and OOD monotonic skew + 20-sigma outliers. y in 0..2."
    )
    kit = (
        "HeuristicKit [Zero-GD Tabular ML — Simplest Kaggle RankGauss Heuristic]:\n"
        "1. Impute `NaN`s with training column medians (never means!).\n"
        "2. Apply **RankGauss** (map each column to empirical rank percentiles -> inverse normal quantile): "
        "4 lines of NumPy make features 100% invariant to monotonic skew (`exp(x)`, `|x|^p`) AND immune to 20-sigma outliers!\n"
        "3. Expand degree-2 pairwise interactions `(x_i * x_j, |x_i|)` + closed-form L2 Ridge / RBF Kernel Ridge!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("accuracy", 0.0) < 75.0:
            return ["Raw linear features collapse on `x_i * x_j` XOR terms & 20-sigma outliers! Use median imputation + RankGauss quantiles + pairwise products + Ridge."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        if not _TAB_CACHE:
            _TAB_CACHE["train"] = _gen_tabular(7101, 420, ood=False)
            _TAB_CACHE["id"] = _gen_tabular(7102, 240, ood=False)
            _TAB_CACHE["ood"] = _gen_tabular(7199, 300, ood=True)
        X_tr, y_tr = _TAB_CACHE["train"]
        X_ev, y_ev = _TAB_CACHE[split]
        m = cls()
        try:
            m.fit(X_tr.copy(), y_tr.copy())
            t0 = time.perf_counter()
            pr = np.asarray(m.predict(X_ev.copy()), dtype=np.int64).reshape(-1)
            dt = time.perf_counter() - t0
        except Exception as exc:
            return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
        if pr.shape != y_ev.shape:
            return TaskEvalResult(self.name, split, error=f"Expected {y_ev.shape}, got {pr.shape}")
        acc = (pr == y_ev).astype(np.float64)
        chunks = [float(np.mean(c) * 100.0) for c in np.array_split(acc, 4)]
        return TaskEvalResult(
            self.name, split, float(np.mean(acc) * 100.0), chunks, (dt / len(X_ev)) * 1000.0,
            {"accuracy": round(float(np.mean(acc) * 100.0), 2)},
        )


# ---------------------------------------------------------------------------
# 3. ml_timeseries (Anomaly-Robust Multi-Seasonal Time-Series Forecasting)
# ---------------------------------------------------------------------------


def _gen_series(seed: int, ood: bool) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    t = np.arange(152, dtype=np.float64)
    p1 = float(rng.uniform(11.0, 17.0) if not ood else rng.uniform(8.5, 22.0))
    p2 = p1 / 2.0
    a1, a2 = float(rng.uniform(0.9, 1.5)), float(rng.uniform(0.35, 0.75))
    ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
    slope = float(rng.uniform(-0.025, 0.025))
    base = float(rng.uniform(-1.5, 1.5)) + slope * t + a1 * np.sin(2 * math.pi * t / p1 + ph1) + a2 * np.cos(2 * math.pi * t / p2 + ph2)

    # Regime level shift in history so stale global means fail!
    cp = int(rng.integers(52, 88))
    shift = float(rng.choice([-1.8, 1.8]) * rng.uniform(0.7, 1.3)) if ood else float(rng.uniform(-0.6, 0.6))
    base[cp:] += shift

    scale = float(np.std(base[cp:128]) + 0.35)
    obs = base[:128] + rng.normal(0.0, 0.12 if not ood else 0.16, size=128)
    if ood:
        n_sp = int(rng.integers(4, 8))
        sp_idx = rng.choice(128, size=n_sp, replace=False)
        obs[sp_idx] += rng.choice([-1.0, 1.0], size=n_sp) * rng.uniform(4.5, 8.5, size=n_sp)
    return obs, base[128:], scale


@register_task
class MLTimeSeriesTask(BaseTask):
    name = "ml_timeseries"
    track = "ml_opt"
    domain = "Spike-Robust Seasonal Time-Series Forecasting"
    policy_class = "Forecaster"
    target_latency_ms = 0.50
    interface_hint = (
        "Define `class Forecaster` with `forecast(self, series: np.ndarray, horizon: int = 24) -> np.ndarray` "
        "returning shape (24,) given noisy history `series` of length 128 (with OOD +/-7-sigma spikes & regime level shifts)."
    )
    kit = (
        "HeuristicKit [Time-Series Forecasting — Hampel Despike + Changepoint + FFT Ridge]:\n"
        "1. Despike sensor glitches with a 5-point rolling median / MAD Hampel filter (`|y - med| > 2.8 * MAD -> med`).\n"
        "2. Detect level-shift changepoint in `t in [40..104]` via max rolling-median jump and fit only post-shift tail!\n"
        "3. Extract dominant frequencies via zero-padded FFT peaks and solve closed-form `[1, damped_t, sin/cos]` Ridge!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("mean_nmae", 1.0) > 0.35:
            return ["High forecast MAE! Filter out sensor spikes with a rolling median before FFT/trend fitting, and window after level-shift changepoints."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        ood = split == "ood"
        seeds = list(range(6100, 6124)) if not ood else list(range(6500, 6532))
        fc = cls()
        per_seed, nmaes, elapsed = [], [], 0.0
        for s in seeds:
            hist, truth, sc = _gen_series(s, ood=ood)
            t0 = time.perf_counter()
            try:
                pred = np.asarray(fc.forecast(hist.copy(), 24), dtype=np.float64).reshape(-1)
            except Exception as exc:
                return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
            elapsed += time.perf_counter() - t0
            if pred.shape != (24,) or not np.all(np.isfinite(pred)):
                return TaskEvalResult(self.name, split, error=f"Invalid forecast shape/NaN: {pred.shape}")
            nmae = float(np.mean(np.abs(pred - truth)) / sc)
            nmaes.append(nmae)
            per_seed.append(float(np.clip(100.0 * math.exp(-1.15 * max(0.0, nmae - 0.06)), 0.0, 100.0)))
        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / len(seeds)) * 1000.0,
            {"mean_nmae": round(float(np.mean(nmaes)), 3), "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]]},
        )


# ---------------------------------------------------------------------------
# 4. ml_bandit (Non-Stationary Contextual Bandit under Regime Drift)
# ---------------------------------------------------------------------------


@register_task
class MLBanditTask(BaseTask):
    name = "ml_bandit"
    track = "ml_opt"
    domain = "Non-Stationary Contextual Bandit (LinUCB)"
    policy_class = "BanditPolicy"
    target_latency_ms = 0.25
    interface_hint = (
        "Define `class BanditPolicy` with `reset(self, n_arms: int, dim: int)`, "
        "`act(self, context: np.ndarray, step: int) -> int` in 0..5, and "
        "`update(self, context: np.ndarray, arm: int, reward: float, step: int)` over 240 steps (`dim=8`; OOD has mid-stream reward-regime flips!)."
    )
    kit = (
        "HeuristicKit [Contextual Bandit under Concept Drift — Discounted LinUCB]:\n"
        "1. Maintain per-arm discounted covariance `A_a = gamma * A_a + (1 - gamma)*lambda*I + x x^T` and `b_a = gamma * b_a + clip(r)*x` (`gamma ~ 0.965`).\n"
        "2. Pick `argmax_a (theta_a^T x + alpha * sqrt(x^T A_a^{-1} x))` so stale pre-drift weights decay exponentially while uncertainty re-inflates!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("optimal_arm_pct", 0.0) < 65.0:
            return ["Low optimal-arm rate! Use contextual linear ridge (`LinUCB`) with exponential forgetting `gamma ~ 0.96` for OOD regime shifts."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        ood = split == "ood"
        seeds = list(range(4100, 4116)) if not ood else list(range(4500, 4520))
        n_arms, dim, T = 6, 8, 240
        per_seed, opt_pcts = [], []
        calls, elapsed = 0, 0.0

        for s in seeds:
            rng = np.random.default_rng(s)
            thetas = rng.normal(0.0, 1.0, size=(n_arms, dim))
            thetas /= np.linalg.norm(thetas, axis=1, keepdims=True) + 1e-8
            pol = cls()
            if hasattr(pol, "reset"):
                pol.reset(n_arms, dim)

            got_sum, opt_sum, rand_sum, opt_hits = 0.0, 0.0, 0.0, 0
            for t in range(T):
                if ood and t in (80, 160):
                    # Abrupt concept drift: cyclic arm permutation + sign flip!
                    thetas = -np.roll(thetas, 2, axis=0)
                x = rng.normal(0.0, 1.0, size=dim)
                x[0] = 1.0
                x /= np.linalg.norm(x)
                means = thetas @ x
                t0 = time.perf_counter()
                try:
                    a = int(pol.act(x.copy(), t))
                except Exception as exc:
                    return TaskEvalResult(self.name, split, error=f"act() error: {exc}")
                if not (0 <= a < n_arms):
                    return TaskEvalResult(self.name, split, error=f"Invalid arm {a}")
                noise = float(rng.standard_cauchy() * 0.12) if (ood and rng.random() < 0.10) else float(rng.normal(0.0, 0.18))
                rew = float(means[a]) + noise
                try:
                    pol.update(x.copy(), a, rew, t)
                except Exception as exc:
                    return TaskEvalResult(self.name, split, error=f"update() error: {exc}")
                elapsed += time.perf_counter() - t0
                calls += 1

                got_sum += float(means[a])
                opt_sum += float(np.max(means))
                rand_sum += float(np.mean(means))
                opt_hits += int(a == int(np.argmax(means)))

            norm_sc = (got_sum - rand_sum) / max(opt_sum - rand_sum, 1e-6) * 100.0
            per_seed.append(float(np.clip(norm_sc, 0.0, 100.0)))
            opt_pcts.append(opt_hits / T * 100.0)

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(calls, 1)) * 1000.0,
            {"optimal_arm_pct": round(float(np.mean(opt_pcts)), 1), "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]]},
        )
