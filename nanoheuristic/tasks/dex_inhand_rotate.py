"""Task D1: dex_inhand_rotate — 3-Finger Dexterous In-Hand Object Reorientation.

Models 3-fingered in-hand manipulation under gravity, finite finger joint limits [-0.45, +0.45] rad,
and Coulomb friction cones (|F_t| <= mu * F_n). Because a single twist stalls at the joint limit
(0.45 rad) while target rotations are 1.8..3.2 rad, policies must coordinate **3-finger gaiting**
(2 fingers pinch-support & rotate while 1 finger releases, resets its joint angle, and re-grasps).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

ID_SEEDS = list(range(500, 516))
OOD_SEEDS = list(range(5000, 5024))


class DexInHandRotateEnv:
    dt = 0.02
    max_steps = 220
    q_limit = 0.45
    f_max = 18.0

    def __init__(self, seed: int, ood: bool = False):
        self.rng = r = np.random.default_rng(seed)
        direction = 1.0 if (seed % 2 == 0) else -1.0
        if not ood:
            self.mass = 0.32
            self.radius = 0.045
            self.mu = 0.85
            self.com_ecc = 0.002
            self.target_angle = direction * float(r.uniform(1.9, 2.4))
            self.shake_amp = 0.0
            self.noise = 0.004
        else:
            self.mass = float(r.uniform(0.38, 0.52))
            self.radius = float(r.uniform(0.038, 0.055))
            self.mu = float(r.uniform(0.52, 0.68))
            self.com_ecc = float(r.uniform(0.008, 0.016))
            self.target_angle = direction * float(r.uniform(2.5, 3.3))
            self.shake_amp = float(r.uniform(0.9, 1.8))
            self.noise = 0.010

        self.inertia = 0.0045 + 0.5 * self.mass * self.radius * self.radius
        self.shake_phase = float(r.uniform(0.0, 2.0 * math.pi))
        self.reset()

    def reset(self) -> np.ndarray:
        self.step_idx = 0
        self.theta = float(self.rng.uniform(-0.08, 0.08))
        self.omega = 0.0
        self.z_slip = 0.0
        self.vz_slip = 0.0
        self.q = self.rng.uniform(-0.08, 0.08, size=3).astype(np.float64)
        self.fn = np.array([8.0, 8.0, 8.0], dtype=np.float64)
        self.last_slip_rate = 0.0
        self.dropped = False
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        err = self.target_angle - self.theta
        obs = np.array([
            err,
            self.omega,
            self.z_slip,
            self.vz_slip,
            self.q[0], self.fn[0] / self.f_max,
            self.q[1], self.fn[1] / self.f_max,
            self.q[2], self.fn[2] / self.f_max,
            self.last_slip_rate,
            math.sin(self.theta),
            math.cos(self.theta),
            self.step_idx / self.max_steps,
        ], dtype=np.float64)
        if self.noise > 0:
            obs[:11] += self.rng.normal(0.0, self.noise, size=11)
        return obs

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape[0] != 6 or not np.all(np.isfinite(a)):
            a = np.zeros(6, dtype=np.float64)
        a = np.clip(a, -1.0, 1.0)

        dq_cmd = a[0::2] * 3.2  # rad/s joint velocity command
        fn_target = 0.5 * (a[1::2] + 1.0) * self.f_max  # [0, f_max] N
        # Fast radial finger lift-off when releasing (fn_target < 0.8), smooth compliance when squeezing
        self.fn = np.where(fn_target < 0.8, 0.0, 0.55 * self.fn + 0.45 * fn_target)

        old_q = self.q.copy()
        self.q = np.clip(self.q + self.dt * dq_cmd, -self.q_limit, self.q_limit)
        dq_actual = (self.q - old_q) / self.dt

        # Contact traction & rotational dynamics
        in_contact = self.fn > 0.6
        torque = -self.mass * 9.81 * self.com_ecc * math.sin(self.theta) - 0.0012 * self.omega
        slip_sum = 0.0
        for i in range(3):
            if in_contact[i]:
                v_rel = (dq_actual[i] - self.omega) * self.radius
                ft_raw = 28.0 * v_rel
                ft_lim = self.mu * self.fn[i]
                ft = float(np.clip(ft_raw, -ft_lim, ft_lim))
                if abs(ft_raw) > ft_lim:
                    slip_sum += abs(v_rel)
                torque += ft * self.radius

        self.omega = float(np.clip(self.omega + self.dt * (torque / self.inertia), -12.0, 12.0))
        self.theta += self.dt * self.omega

        # Vertical anti-gravity grasp stability (need >=2 fingers or sufficient friction support)
        t = self.step_idx * self.dt
        shake = self.shake_amp * math.sin(5.5 * t + self.shake_phase) if self.shake_amp > 0 else 0.0
        active_fingers = int(np.sum(self.fn > 1.8))
        support = float(self.mu * np.sum(self.fn)) * (0.55 if active_fingers < 2 else 1.0)
        load = self.mass * (9.81 + max(0.0, shake))
        if support < load:
            acc_drop = (load - support) / self.mass
            self.vz_slip += self.dt * acc_drop
        else:
            self.vz_slip = max(0.0, self.vz_slip * 0.6)
        self.z_slip += self.dt * self.vz_slip
        self.last_slip_rate = slip_sum + self.vz_slip
        self.step_idx += 1

        if self.z_slip > 0.045:
            self.dropped = True

        err = abs(self.target_angle - self.theta)
        init_mag = max(abs(self.target_angle), 1e-3)
        prog = max(0.0, 1.0 - err / init_mag)
        precision_bonus = 0.35 * math.exp(-12.0 * err * err)
        effort_pen = 0.015 * float(np.mean((self.fn / self.f_max) ** 2))
        reward = 0.65 * prog + precision_bonus - effort_pen - 0.5 * self.vz_slip
        if self.dropped:
            reward -= 1.5

        done = self.dropped or (self.step_idx >= self.max_steps)
        return self._get_obs(), reward, done, {
            "err": err,
            "success": (not self.dropped) and (err < 0.18),
            "dropped": self.dropped,
        }


@register_task
class DexInHandRotateTask(BaseTask):
    name = "dex_inhand_rotate"
    track = "dex"
    domain = "Dexterous In-Hand Gaiting"
    policy_class = "Policy"
    target_latency_ms = 0.35
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs, step) -> np.ndarray` (shape (6,) in [-1,1]: "
        "[dq0, fn0, dq1, fn1, dq2, fn2]). obs = [angle_err, omega, z_slip, vz_slip, q0, fn0, q1, fn1, q2, fn2, "
        "slip_rate, sin_th, cos_th, step_frac]. Finger angles q_i clip at +-0.45 rad!"
    )
    kit = (
        "HeuristicKit [3-Finger Dexterous Gaiting]:\n"
        "1. Finger limits are +-0.45 rad while targets are ~2.5 rad: use 3-phase finger gaiting (at any time >=2 fingers "
        "pinch firmly & drive toward sign(angle_err), while 1 finger near its limit releases fn=-1 and resets to -0.40*dir).\n"
        "2. Boost normal grip fn dynamically whenever `vz_slip > 0` or `slip_rate > 0` (slip reflex for low-mu OOD).\n"
        "3. Dampen velocity smoothly when `|angle_err| < 0.25` to hold exact target angle without overshoot."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("drop_rate", 0) > 5.0:
            hints.append("Objects dropping! Keep >=2 fingers squeezing firmly at all times and boost grip when vz_slip > 0.")
        if diag.get("mean_final_err_rad", 9.0) > 0.8:
            hints.append("Stalled at finger joint limits (+-0.45 rad)! Implement 3-finger cyclic gaiting (release 1 finger, reset q, re-grasp).")
        elif diag.get("success_rate", 0) < 80.0:
            hints.append("Close to target but imprecise: add PD angular damping when |angle_err| < 0.3 rad.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        per_seed, final_errs = [], []
        drops, succs, steps, elapsed = 0, 0, 0, 0.0

        for seed in seeds:
            env = DexInHandRotateEnv(seed=seed, ood=ood)
            obs = env.reset()
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"dt": env.dt, "q_limit": env.q_limit, "max_steps": env.max_steps})

            ep_ret = 0.0
            info: dict[str, Any] = {"err": abs(env.target_angle), "success": False, "dropped": False}
            for step in range(env.max_steps):
                t0 = time.perf_counter()
                try:
                    act = policy.act(obs.copy(), step)
                except Exception as exc:
                    return TaskEvalResult(self.name, split, per_seed_scores=per_seed, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                obs, rew, done, info = env.step(act)
                ep_ret += rew
                if done:
                    break

            bonus = 18.0 if info["success"] else 0.0
            score = float(np.clip((ep_ret / 165.0) * 82.0 + bonus, 0.0, 100.0))
            if info["dropped"]:
                score = min(score, 15.0)
            per_seed.append(score)
            drops += int(info["dropped"])
            succs += int(info["success"])
            final_errs.append(info["err"])

        return TaskEvalResult(
            self.name,
            split,
            float(np.mean(per_seed)),
            per_seed,
            (elapsed / max(steps, 1)) * 1000.0,
            {
                "success_rate": round(succs / len(seeds) * 100.0, 1),
                "drop_rate": round(drops / len(seeds) * 100.0, 1),
                "mean_final_err_rad": round(float(np.mean(final_errs)), 3),
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            },
        )
