"""Task 1: Control-PendulumCart — Continuous nonlinear swing-up & moving-target tracking."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from miniheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

ID_SEEDS = list(range(100, 116))
OOD_SEEDS = list(range(1000, 1024))


class PendulumCartEnv:
    """Pure-NumPy RK4 nonlinear cart-pole (theta=0 upright, theta=pi hanging down)."""

    dt = 0.02
    max_steps = 300
    x_limit = 2.4
    g = 9.81

    def __init__(self, seed: int, ood: bool = False):
        self.rng = r = np.random.default_rng(seed)
        if not ood:
            self.m_c, self.m_p, self.L, self.force_mag = 1.0, 0.15, 0.5, 14.0
            self.friction_c, self.friction_p = 0.05, 0.005
            self.obs_noise, self.wind_amp = 0.008, 0.0
            self.target_freq, self.target_amp = 0.55, 0.75
        else:
            self.m_c = float(r.uniform(0.95, 1.15))
            self.m_p = float(r.uniform(0.17, 0.21))
            self.L = float(r.uniform(0.55, 0.65))
            self.force_mag = float(r.uniform(13.0, 15.0))
            self.friction_c = float(r.uniform(0.04, 0.10))
            self.friction_p = float(r.uniform(0.004, 0.012))
            self.obs_noise = 0.018
            self.wind_amp = float(r.uniform(0.8, 1.6))
            self.target_freq = float(r.uniform(0.7, 1.05))
            self.target_amp = float(r.uniform(0.85, 1.15))

        self.phase = float(r.uniform(0.0, 2.0 * math.pi))
        self.wind_phase = float(r.uniform(0.0, 2.0 * math.pi))
        self.state = np.zeros(4, dtype=np.float64)
        self.step_idx = 0

    def reset(self) -> np.ndarray:
        self.step_idx = 0
        r = self.rng
        self.state = np.array([
            float(r.uniform(-0.35, 0.35)),
            float(r.uniform(-0.2, 0.2)),
            math.pi + float(r.uniform(-0.35, 0.35)),
            float(r.uniform(-0.3, 0.3)),
        ], dtype=np.float64)
        return self._get_obs()

    def _target(self, t: float) -> tuple[float, float]:
        ang = self.target_freq * t + self.phase
        return self.target_amp * math.sin(ang), self.target_amp * self.target_freq * math.cos(ang)

    def _get_obs(self) -> np.ndarray:
        x, xd, th, thd = self.state
        tx, tv = self._target(self.step_idx * self.dt)
        obs = np.array([x, xd, math.cos(th), math.sin(th), thd, tx, tv], dtype=np.float64)
        if self.obs_noise > 0:
            obs[:5] += self.rng.normal(0.0, self.obs_noise, size=5)
        return obs

    def _deriv(self, s: np.ndarray, force: float, wind: float) -> np.ndarray:
        _, xd, th, thd = s
        st, ct = math.sin(th), math.cos(th)
        tot_m, ml = self.m_c + self.m_p, self.m_p * self.L
        temp = (force - self.friction_c * xd + wind + ml * thd * thd * st) / tot_m
        th_acc = (self.g * st - ct * temp - self.friction_p * thd / ml) / (
            self.L * (4.0 / 3.0 - (self.m_p * ct * ct) / tot_m)
        )
        return np.array([xd, temp - (ml * th_acc * ct) / tot_m, thd, th_acc], dtype=np.float64)

    def step(self, action: float) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        u = float(np.clip(action, -1.0, 1.0))
        u = u if math.isfinite(u) else 0.0
        force = u * self.force_mag
        t = self.step_idx * self.dt
        wind = self.wind_amp * math.sin(1.7 * t + self.wind_phase) if self.wind_amp > 0 else 0.0

        s, dt = self.state, self.dt
        k1 = self._deriv(s, force, wind)
        k2 = self._deriv(s + 0.5 * dt * k1, force, wind)
        k3 = self._deriv(s + 0.5 * dt * k2, force, wind)
        k4 = self._deriv(s + dt * k3, force, wind)
        self.state = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.step_idx += 1

        x, _, th, _ = self.state
        tx, _ = self._target(self.step_idx * dt)
        cos_th, pos_err = math.cos(th), abs(x - tx)
        track = math.exp(-1.2 * pos_err * pos_err) if cos_th > 0.7 else 0.0
        reward = 0.65 * (0.5 * (cos_th + 1.0)) + 0.35 * track - 0.02 * (u * u)

        oob = abs(x) > self.x_limit
        if oob:
            reward -= 1.0
        return self._get_obs(), reward, oob or (self.step_idx >= self.max_steps), {
            "upright": cos_th > 0.85, "pos_err": pos_err, "out_of_bounds": oob,
        }


@register_task
class ControlPendulumTask(BaseTask):
    name = "control_pendulum"
    domain = "Continuous Control"
    policy_class = "Policy"
    target_latency_ms = 0.25
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs, step) -> float` in [-1, 1]. "
        "obs = [x, x_dot, cos(th), sin(th), th_dot, target_x, target_vx], th=0 upright."
    )
    kit = (
        "HeuristicKit [Continuous Control]:\n"
        "1. Energy swing-up: E = 0.5*thd^2/omega_sq + (cos_th - 1); u ~ k_e*E*sign(thd*cos_th) - k_xc*x - k_vc*xd.\n"
        "2. Smooth handoff to upright LQR/PD: u = k_th*sin_th + k_thd*thd + k_x*(x - tx) + k_v*(xd - tv).\n"
        "3. Or compose `swingup_energy_control`, `upright_lqr_control`, `smooth_blend` from `miniheuristic.primitives`."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("oob_rate", 0) > 0.1:
            hints.append("High OOB rate: add cart-centering potential or soft wall barrier when |x| > 1.5.")
        if diag.get("swingup_fail_rate", 0) > 0.1 or diag.get("mean_upright_frac", 0) < 0.65:
            hints.append("Slow/failed swing-up: check energy-shaping sign convention before switching to upright LQR.")
        if (pe := diag.get("mean_upright_pos_err")) is not None and pe > 0.35:
            hints.append("High tracking error: include (x - target_x) and (x_dot - target_vx) in upright feedback.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        per_seed, upright_fracs, track_errs = [], [], []
        total_steps, total_time, oob_count, never_up = 0, 0.0, 0, 0

        for seed in seeds:
            env = PendulumCartEnv(seed=seed, ood=ood)
            obs = env.reset()
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"dt": env.dt, "x_limit": env.x_limit, "max_steps": env.max_steps})

            ep_ret, up_steps, hit_oob, ep_errs = 0.0, 0, False, []
            for step in range(env.max_steps):
                t0 = time.perf_counter()
                try:
                    act = policy.act(obs.copy(), step)
                except Exception as exc:
                    return TaskEvalResult(self.name, split, per_seed_scores=per_seed, error=f"Runtime error: {exc}")
                total_time += time.perf_counter() - t0
                total_steps += 1
                obs, rew, done, info = env.step(act)
                ep_ret += rew
                if info["upright"]:
                    up_steps += 1
                    ep_errs.append(info["pos_err"])
                if info["out_of_bounds"]:
                    hit_oob = True
                    break
                if done:
                    break

            per_seed.append(float(np.clip(ep_ret / 260.0 * 100.0, 0.0, 100.0)))
            oob_count += int(hit_oob)
            never_up += int(up_steps < 10)
            upright_fracs.append(up_steps / env.max_steps)
            if ep_errs:
                track_errs.append(float(np.mean(ep_errs)))

        return TaskEvalResult(
            self.name,
            split,
            float(np.mean(per_seed)),
            per_seed,
            (total_time / max(total_steps, 1)) * 1000.0,
            {
                "oob_rate": round(oob_count / len(seeds), 3),
                "swingup_fail_rate": round(never_up / len(seeds), 3),
                "mean_upright_frac": round(float(np.mean(upright_fracs)), 3),
                "mean_upright_pos_err": round(float(np.mean(track_errs)), 3) if track_errs else None,
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
                "score_std": round(float(np.std(per_seed)), 2),
            },
        )
