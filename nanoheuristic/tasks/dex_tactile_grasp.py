"""Task D2: dex_tactile_grasp — Blind Tactile Slip-Reflex Fragile Grasp & Perturbed Lift.

The gripper must close onto, probe, and lift objects of UNKNOWN mass, UNKNOWN friction mu,
UNKNOWN stiffness k_stiff, and UNKNOWN crush force F_crush!
Crucially, stiff heavy cans require 14-22 N (crush >30 N), whereas soft fragile eggs/cups
crush at 8.5-12 N (require only 3-6 N). No constant grip force works across episodes:
policies must estimate stiffness `fn / deform` + react via **incipient-slip tactile reflex**!
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

ID_SEEDS = list(range(600, 616))
OOD_SEEDS = list(range(6000, 6024))


class DexTactileGraspEnv:
    dt = 0.02
    max_steps = 180
    f_max = 32.0

    def __init__(self, seed: int, ood: bool = False):
        self.rng = r = np.random.default_rng(seed)
        kind = seed % 3  # 0: fragile-soft, 1: medium-slippery, 2: heavy-stiff
        if kind == 0:
            self.mass = float(r.uniform(0.12, 0.22 if not ood else 0.28))
            self.mu = float(r.uniform(0.68, 0.85) if not ood else r.uniform(0.55, 0.70))
            self.stiffness = float(r.uniform(180.0, 320.0))  # soft -> high deformation
            self.f_crush = float(r.uniform(9.5, 12.5) if not ood else r.uniform(8.2, 10.5))
        elif kind == 1:
            self.mass = float(r.uniform(0.35, 0.55))
            self.mu = float(r.uniform(0.48, 0.62) if not ood else r.uniform(0.38, 0.50))
            self.stiffness = float(r.uniform(550.0, 850.0))
            self.f_crush = float(r.uniform(17.0, 22.0) if not ood else r.uniform(15.0, 18.5))
        else:
            self.mass = float(r.uniform(0.75, 1.05 if not ood else 1.25))
            self.mu = float(r.uniform(0.58, 0.75) if not ood else r.uniform(0.48, 0.62))
            self.stiffness = float(r.uniform(1400.0, 2200.0))  # rigid -> tiny deformation
            self.f_crush = float(r.uniform(27.0, 34.0))

        self.z_goal = float(r.uniform(0.28, 0.38))
        self.lat_amp = float(r.uniform(0.4, 0.9) if not ood else r.uniform(1.4, 2.6))
        self.lat_phase = float(r.uniform(0.0, 2.0 * math.pi))
        self.noise = 0.004 if not ood else 0.012
        self.reset()

    def reset(self) -> np.ndarray:
        self.step_idx = 0
        self.z_hand = 0.0
        self.vz_hand = 0.0
        self.z_obj = 0.0
        self.aperture = 0.025  # distance before contact (0 = touching surface)
        self.fn = 0.0
        self.v_slip = 0.0
        self.cum_slip = 0.0
        self.crushed = False
        self.dropped = False
        self.lat_acc = 0.0
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        deform = (self.fn / self.stiffness) if self.fn > 0 else 0.0
        obs = np.array([
            self.z_hand,
            self.vz_hand,
            self.z_goal - self.z_obj,
            max(0.0, self.aperture),
            1.0 if self.fn > 0.2 else 0.0,
            self.fn / self.f_max,
            self.v_slip,
            deform * 100.0,  # in cm for clean scale (~0.1 .. 5.0)
            self.lat_acc / 5.0,
            self.step_idx / self.max_steps,
        ], dtype=np.float64)
        if self.noise > 0:
            obs[5:9] += self.rng.normal(0.0, self.noise, size=4)
        return obs

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape[0] != 2 or not np.all(np.isfinite(a)):
            a = np.zeros(2, dtype=np.float64)
        a = np.clip(a, -1.0, 1.0)

        # Vertical hand motion (smooth velocity servo)
        vz_cmd = a[0] * 0.42
        az_hand = np.clip((vz_cmd - self.vz_hand) / self.dt, -5.0, 5.0)
        self.vz_hand += self.dt * float(az_hand)
        self.z_hand = float(np.clip(self.z_hand + self.dt * self.vz_hand, 0.0, 0.55))

        # Grip closure & normal force: grip_cmd in [-1, 1] maps to target force [0, f_max]
        fn_target = 0.5 * (a[1] + 1.0) * self.f_max
        if self.aperture > 0.0:
            close_vel = (fn_target / self.f_max) * 0.45 if fn_target > 0.8 else -0.25
            self.aperture = float(np.clip(self.aperture - self.dt * close_vel, 0.0, 0.04))
            self.fn = 0.0
        if self.aperture <= 0.0:
            if fn_target < 0.4:
                self.aperture = 0.003
                self.fn = 0.0
            else:
                self.fn = max(0.0, 0.55 * self.fn + 0.45 * fn_target)

        t = self.step_idx * self.dt
        self.lat_acc = self.lat_amp * math.sin(6.0 * t + self.lat_phase) if self.z_obj > 0.02 else 0.0

        if self.fn > self.f_crush:
            self.crushed = True

        # Object vertical dynamics & incipient slip
        if self.fn > 0.2 and not self.crushed:
            f_req = self.mass * (9.81 + max(0.0, float(az_hand)) + 0.65 * abs(self.lat_acc)) / self.mu
            # Incipient micro-slip appears when fn < 1.18 * f_req (early tactile warning before macro slip!)
            if self.fn < f_req:
                macro_slip = (f_req - self.fn) / max(self.mass, 0.1) * 0.045
                self.v_slip = float(np.clip(macro_slip, 0.0, 1.2))
                self.z_obj = max(0.0, self.z_obj + self.dt * (self.vz_hand - self.v_slip))
                if self.z_hand > 0.02:
                    self.cum_slip += self.dt * self.v_slip
            elif self.fn < 1.20 * f_req:
                # Micro-slip vibration cue (lets tactile reflex tighten before dropping!)
                ratio = (1.20 * f_req - self.fn) / (0.20 * f_req + 1e-6)
                self.v_slip = 0.035 * ratio
                self.z_obj = max(0.0, self.z_obj + self.dt * self.vz_hand)
            else:
                self.v_slip = 0.0
                self.z_obj = max(0.0, self.z_obj + self.dt * self.vz_hand)
        else:
            self.v_slip = 0.0
            if self.z_obj > 0.0:
                self.z_obj = max(0.0, self.z_obj - self.dt * 0.8)
                self.dropped = True

        if self.cum_slip > 0.045:
            self.dropped = True

        self.step_idx += 1
        z_err = abs(self.z_goal - self.z_obj)
        height_score = math.exp(-18.0 * z_err * z_err) if self.z_obj > 0.03 else 0.0
        gentle_pen = 0.04 * (self.fn / self.f_crush) ** 2
        reward = height_score - gentle_pen - 0.4 * self.v_slip
        if self.crushed or self.dropped:
            reward -= 2.0

        done = self.crushed or self.dropped or (self.step_idx >= self.max_steps)
        return self._get_obs(), reward, done, {
            "crushed": self.crushed,
            "dropped": self.dropped,
            "z_err": z_err,
            "success": (not self.crushed) and (not self.dropped) and (z_err < 0.035),
        }


@register_task
class DexTactileGraspTask(BaseTask):
    name = "dex_tactile_grasp"
    track = "dex"
    domain = "Dexterous Tactile Manipulation"
    policy_class = "Policy"
    target_latency_ms = 0.30
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs, step) -> np.ndarray` (shape (2,) in [-1,1]: "
        "[lift_vel_cmd, grip_force_cmd]). obs = [z_hand, vz_hand, z_goal_err, aperture, contact, fn_norm, "
        "v_slip, deform_cm, lat_acc_norm, step_frac]. fn_norm=fn/32. Avoid crushing fragile objects or dropping heavy ones!"
    )
    kit = (
        "HeuristicKit [Tactile Slip-Reflex Grasp]:\n"
        "1. Phase 1 (Close & Probe): close gently until `contact > 0.5`; estimate stiffness `k_est ~ fn / max(deform_cm, 1e-4)` "
        "to cap safe maximum force (soft high-deform objects crush around 8-10 N!).\n"
        "2. Phase 2 (Incipient-Slip Reflex): micro-slip (`v_slip > 0.004`) fires BEFORE macro drop! Integrate force upward "
        "`f_des += k_slip * v_slip` when micro-slip appears, and relax slightly when `v_slip == 0`, plus feedforward `|lat_acc|`.\n"
        "3. Lift smoothly (low jerk `az`) so inertial spike doesn't demand excessive crush-inducing grip force."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("crush_rate", 0) > 5.0:
            hints.append("Crushing fragile objects! Estimate stiffness from `fn_norm / deform_cm` and start with gentle 3-4 N probe.")
        if diag.get("drop_rate", 0) > 5.0:
            hints.append("Dropping slippery/heavy objects! React immediately to incipient micro-slip (`v_slip > 0.003`) and lateral acceleration.")
        if diag.get("success_rate", 0) < 80.0 and diag.get("crush_rate", 0) <= 5.0:
            hints.append("Wait for stable contact before lifting and servo `z_goal_err -> 0` smoothly.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        per_seed = []
        crushes, drops, succs, steps, elapsed = 0, 0, 0, 0, 0.0

        for seed in seeds:
            env = DexTactileGraspEnv(seed=seed, ood=ood)
            obs = env.reset()
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"dt": env.dt, "f_max": env.f_max, "max_steps": env.max_steps})

            ep_ret = 0.0
            info: dict[str, Any] = {"crushed": False, "dropped": False, "z_err": 1.0, "success": False}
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

            score = float(np.clip((ep_ret / 125.0) * 80.0 + (20.0 if info["success"] else 0.0), 0.0, 100.0))
            if info["crushed"] or info["dropped"]:
                score = min(score, 10.0)
            per_seed.append(score)
            crushes += int(info["crushed"])
            drops += int(info["dropped"])
            succs += int(info["success"])

        return TaskEvalResult(
            self.name,
            split,
            float(np.mean(per_seed)),
            per_seed,
            (elapsed / max(steps, 1)) * 1000.0,
            {
                "success_rate": round(succs / len(seeds) * 100.0, 1),
                "crush_rate": round(crushes / len(seeds) * 100.0, 1),
                "drop_rate": round(drops / len(seeds) * 100.0, 1),
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            },
        )
