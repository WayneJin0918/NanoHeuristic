"""Task 1: Control-PendulumCart — Continuous nonlinear swing-up & moving-target tracking.

Inspired by MuJoCo continuous control in Heuristic Learning:
- State: [x, x_dot, cos(theta), sin(theta), theta_dot, target_x, target_vx]
  where theta=0 is UPRIGHT, theta=pi is HANGING DOWN.
- Action: continuous horizontal force u in [-1.0, 1.0] (scaled internally to Newtons).
- ID split: 16 dev seeds, nominal physics (m_p=0.15, L=0.5, g=9.81), smooth moving target.
- OOD split: 24 held-out seeds with +25% heavier/longer pole, wind gusts, 2x sensor noise,
  and faster target shifts. Tests whether the policy learned real energy-shaping + LQR/PD
  stabilization rather than brittle open-loop timing.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from miniheuristic.tasks.base import BaseTask, TaskEvalResult

ID_SEEDS = list(range(100, 116))
OOD_SEEDS = list(range(1000, 1024))


class PendulumCartEnv:
    """Pure-NumPy RK4 nonlinear cart-pole with swing-up and moving target."""

    def __init__(self, seed: int, ood: bool = False):
        self.rng = np.random.default_rng(seed)
        self.ood = ood
        self.dt = 0.02
        self.max_steps = 300
        self.x_limit = 2.4

        if not ood:
            self.m_c = 1.0
            self.m_p = 0.15
            self.L = 0.5
            self.g = 9.81
            self.force_mag = 14.0
            self.friction_c = 0.05
            self.friction_p = 0.005
            self.obs_noise = 0.008
            self.wind_amp = 0.0
            self.target_freq = 0.55
            self.target_amp = 0.75
        else:
            self.m_c = float(self.rng.uniform(0.95, 1.15))
            self.m_p = float(self.rng.uniform(0.17, 0.21))
            self.L = float(self.rng.uniform(0.55, 0.65))
            self.g = 9.81
            self.force_mag = float(self.rng.uniform(13.0, 15.0))
            self.friction_c = float(self.rng.uniform(0.04, 0.10))
            self.friction_p = float(self.rng.uniform(0.004, 0.012))
            self.obs_noise = 0.018
            self.wind_amp = float(self.rng.uniform(0.8, 1.6))
            self.target_freq = float(self.rng.uniform(0.7, 1.05))
            self.target_amp = float(self.rng.uniform(0.85, 1.15))

        self.phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.wind_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.state = np.zeros(4, dtype=np.float64)  # [x, x_dot, theta, theta_dot]
        self.step_idx = 0

    def reset(self) -> np.ndarray:
        self.step_idx = 0
        # Start near hanging down (theta ~ pi) with small random perturbation
        x0 = float(self.rng.uniform(-0.35, 0.35))
        xd0 = float(self.rng.uniform(-0.2, 0.2))
        th0 = math.pi + float(self.rng.uniform(-0.35, 0.35))
        thd0 = float(self.rng.uniform(-0.3, 0.3))
        self.state = np.array([x0, xd0, th0, thd0], dtype=np.float64)
        return self._get_obs()

    def _target(self, t: float) -> tuple[float, float]:
        tx = self.target_amp * math.sin(self.target_freq * t + self.phase)
        tv = self.target_amp * self.target_freq * math.cos(self.target_freq * t + self.phase)
        return tx, tv

    def _get_obs(self) -> np.ndarray:
        x, xd, th, thd = self.state
        tx, tv = self._target(self.step_idx * self.dt)
        obs = np.array([x, xd, math.cos(th), math.sin(th), thd, tx, tv], dtype=np.float64)
        if self.obs_noise > 0:
            obs[:5] += self.rng.normal(0.0, self.obs_noise, size=5)
        return obs

    def _deriv(self, s: np.ndarray, force: float, wind: float) -> np.ndarray:
        x, xd, th, thd = s
        st, ct = math.sin(th), math.cos(th)
        total_m = self.m_c + self.m_p
        ml = self.m_p * self.L
        # Cart-pole dynamics where theta=0 is upright
        eff_force = force - self.friction_c * xd + wind
        temp = (eff_force + ml * thd * thd * st) / total_m
        denom = self.L * (4.0 / 3.0 - (self.m_p * ct * ct) / total_m)
        th_acc = (self.g * st - ct * temp - self.friction_p * thd / ml) / denom
        x_acc = temp - (ml * th_acc * ct) / total_m
        return np.array([xd, x_acc, thd, th_acc], dtype=np.float64)

    def step(self, action: float) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        u = float(np.clip(action, -1.0, 1.0))
        if not math.isfinite(u):
            u = 0.0
        force = u * self.force_mag
        t = self.step_idx * self.dt
        wind = self.wind_amp * math.sin(1.7 * t + self.wind_phase) if self.wind_amp > 0 else 0.0

        # RK4 integration
        s = self.state
        k1 = self._deriv(s, force, wind)
        k2 = self._deriv(s + 0.5 * self.dt * k1, force, wind)
        k3 = self._deriv(s + 0.5 * self.dt * k2, force, wind)
        k4 = self._deriv(s + self.dt * k3, force, wind)
        self.state = s + (self.dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.step_idx += 1

        x, xd, th, thd = self.state
        tx, _ = self._target(self.step_idx * self.dt)
        cos_th = math.cos(th)
        # Upright reward in [0, 1] + target tracking bonus when upright - tiny effort cost
        upright = 0.5 * (cos_th + 1.0)  # 1.0 at top, 0.0 at bottom
        pos_err = abs(x - tx)
        track_bonus = math.exp(-1.2 * pos_err * pos_err) if cos_th > 0.7 else 0.0
        effort_pen = 0.02 * (u * u)
        reward = 0.65 * upright + 0.35 * track_bonus - effort_pen

        out_of_bounds = abs(x) > self.x_limit
        done = out_of_bounds or (self.step_idx >= self.max_steps)
        if out_of_bounds:
            reward -= 1.0

        info = {
            "upright": cos_th > 0.85,
            "pos_err": pos_err,
            "out_of_bounds": out_of_bounds,
            "cos_th": cos_th,
        }
        return self._get_obs(), reward, done, info


class ControlPendulumTask(BaseTask):
    name = "control_pendulum"
    domain = "Continuous Control"
    target_latency_ms = 0.25
    interface_hint = (
        "Define `class Policy` with `reset(self, info: dict)` and `act(self, obs: np.ndarray, step: int) -> float` "
        "(action in [-1, 1]). obs = [x, x_dot, cos(theta), sin(theta), theta_dot, target_x, target_vx], "
        "theta=0 is upright, x_limit=2.4, dt=0.02, max_steps=300. Optional module-level `PARAMS = {...}` dict."
    )

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        policy_cls = getattr(module, "Policy", None)
        if policy_cls is None:
            return TaskEvalResult(self.name, split, 0.0, [], 0.0, error="Missing class `Policy`")

        per_seed: list[float] = []
        total_steps = 0
        total_time = 0.0
        oob_count = 0
        never_upright = 0
        upright_fracs: list[float] = []
        track_errs: list[float] = []

        for seed in seeds:
            env = PendulumCartEnv(seed=seed, ood=ood)
            obs = env.reset()
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"dt": env.dt, "x_limit": env.x_limit, "max_steps": env.max_steps})

            ep_ret = 0.0
            upright_steps = 0
            ep_errs: list[float] = []
            hit_oob = False

            for step in range(env.max_steps):
                t0 = time.perf_counter()
                try:
                    act = policy.act(obs.copy(), step)
                except Exception as exc:
                    return TaskEvalResult(
                        self.name, split, 0.0, per_seed, 0.0, error=f"Runtime error: {exc}"
                    )
                total_time += time.perf_counter() - t0
                total_steps += 1

                obs, rew, done, info = env.step(act)
                ep_ret += rew
                if info["upright"]:
                    upright_steps += 1
                    ep_errs.append(info["pos_err"])
                if info["out_of_bounds"]:
                    hit_oob = True
                    break
                if done:
                    break

            # Max theoretical return ~ 275 (first ~25 steps swinging up, ~275 steps near 1.0)
            norm_score = float(np.clip(ep_ret / 260.0 * 100.0, 0.0, 100.0))
            per_seed.append(norm_score)
            if hit_oob:
                oob_count += 1
            if upright_steps < 10:
                never_upright += 1
            upright_fracs.append(upright_steps / env.max_steps)
            if ep_errs:
                track_errs.append(float(np.mean(ep_errs)))

        mean_score = float(np.mean(per_seed))
        latency_ms = (total_time / max(total_steps, 1)) * 1000.0
        diagnostics = {
            "oob_rate": round(oob_count / len(seeds), 3),
            "swingup_fail_rate": round(never_upright / len(seeds), 3),
            "mean_upright_frac": round(float(np.mean(upright_fracs)), 3),
            "mean_upright_pos_err": round(float(np.mean(track_errs)), 3) if track_errs else None,
            "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            "score_std": round(float(np.std(per_seed)), 2),
        }
        return TaskEvalResult(self.name, split, mean_score, per_seed, latency_ms, diagnostics)
