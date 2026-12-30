"""Task D3: dex_pusht — Contact-Rich Non-Prehensile Push-T Pose Alignment.

Inspired by the iconic Push-T manipulation benchmark in Embodied AI:
A circular fingertip pusher manipulates a rigid T-shaped block (modeled via 4 rigid collision
disks forming the stem and crossbar of the T) under planar quasi-static/damped sliding physics
to align both 2D position `(bx, by)` and orientation `b_theta` with goal `(gx, gy, g_theta)`.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

ID_SEEDS = list(range(700, 716))
OOD_SEEDS = list(range(7000, 7024))

# 4 collision circles in T-block local frame: stem bottom, stem mid, crossbar left, crossbar right
_T_LOCAL = np.array([
    [0.0, -0.14],
    [0.0, 0.00],
    [-0.12, 0.11],
    [0.12, 0.11],
], dtype=np.float64)
_DISK_R = 0.065
_PUSHER_R = 0.045


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class DexPushTEnv:
    dt = 0.025
    max_steps = 240

    def __init__(self, seed: int, ood: bool = False):
        self.rng = r = np.random.default_rng(seed)
        self.ood = ood
        if not ood:
            self.bx = float(r.uniform(-0.32, 0.32))
            self.by = float(r.uniform(-0.32, 0.20))
            self.bth = float(r.uniform(-1.15, 1.15))
            self.gx = float(r.uniform(-0.12, 0.12))
            self.gy = float(r.uniform(0.10, 0.28))
            self.gth = float(r.uniform(-0.5, 0.5))
            self.lin_drag = 5.2
            self.ang_drag = 0.18
            self.com_shift = 0.0
        else:
            self.bx = float(r.uniform(-0.42, 0.42))
            self.by = float(r.uniform(-0.38, 0.28))
            self.bth = float(r.uniform(-2.85, 2.85))  # up to ~165 deg inverted!
            self.gx = float(r.uniform(-0.22, 0.22))
            self.gy = float(r.uniform(-0.15, 0.32))
            self.gth = float(r.uniform(-1.4, 1.4))
            self.lin_drag = float(r.uniform(4.2, 6.8))
            self.ang_drag = float(r.uniform(0.14, 0.26))
            self.com_shift = float(r.uniform(-0.025, 0.025))

        self.px_init = float(np.clip(self.bx + r.uniform(-0.28, 0.28), -0.7, 0.7))
        self.py_init = float(np.clip(self.by - 0.26, -0.7, 0.7))
        self.init_state = (self.bx, self.by, self.bth, self.px_init, self.py_init)
        self.reset()

    def reset(self) -> np.ndarray:
        self.bx, self.by, self.bth, self.px, self.py = self.init_state
        self.pvx = self.pvy = 0.0
        self.bvx = self.bvy = self.bomg = 0.0
        self.step_idx = 0
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        return np.array([
            self.px, self.py, self.pvx, self.pvy,
            self.bx, self.by, math.cos(self.bth), math.sin(self.bth),
            self.gx, self.gy, math.cos(self.gth), math.sin(self.gth),
        ], dtype=np.float64)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape[0] != 2 or not np.all(np.isfinite(a)):
            a = np.zeros(2, dtype=np.float64)
        a = np.clip(a, -1.0, 1.0)

        # Sub-step contact physics (2 substeps for crisp collision stability)
        sub_dt = 0.5 * self.dt
        v_max = 0.85
        min_r = _DISK_R + _PUSHER_R

        for _ in range(2):
            self.pvx = 0.5 * self.pvx + 0.5 * (a[0] * v_max)
            self.pvy = 0.5 * self.pvy + 0.5 * (a[1] * v_max)
            self.px = float(np.clip(self.px + sub_dt * self.pvx, -0.85, 0.85))
            self.py = float(np.clip(self.py + sub_dt * self.pvy, -0.85, 0.85))

            ct, st = math.cos(self.bth), math.sin(self.bth)
            fx_tot = fy_tot = tau_tot = 0.0
            for lx, ly in _T_LOCAL:
                ly_s = ly - self.com_shift
                rx = lx * ct - ly_s * st
                ry = lx * st + ly_s * ct
                wx, wy = self.bx + rx, self.by + ry
                dx, dy = wx - self.px, wy - self.py
                dist = math.hypot(dx, dy)
                if dist < min_r and dist > 1e-6:
                    nx, ny = dx / dist, dy / dist
                    pen = min_r - dist
                    fn = 820.0 * pen
                    # Tangential frictional drag from pusher velocity relative to contact point
                    vcx = self.bvx - self.bomg * ry
                    vcy = self.bvy + self.bomg * rx
                    rel_vx, rel_vy = self.pvx - vcx, self.pvy - vcy
                    vt = rel_vx * (-ny) + rel_vy * nx
                    ft = float(np.clip(35.0 * vt, -0.60 * fn, 0.60 * fn))
                    fx = fn * nx + ft * (-ny)
                    fy = fn * ny + ft * nx
                    fx_tot += fx
                    fy_tot += fy
                    tau_tot += rx * fy - ry * fx
                    # Push fingertip back slightly outside rigid surface
                    self.px -= 0.35 * pen * nx
                    self.py -= 0.35 * pen * ny

            # Quasi-static damped rigid body integration
            self.bvx = (self.bvx + sub_dt * fx_tot) / (1.0 + sub_dt * self.lin_drag)
            self.bvy = (self.bvy + sub_dt * fy_tot) / (1.0 + sub_dt * self.lin_drag)
            self.bomg = (self.bomg + sub_dt * (tau_tot / 0.035)) / (1.0 + sub_dt * (self.ang_drag / 0.035))
            self.bx = float(np.clip(self.bx + sub_dt * self.bvx, -0.80, 0.80))
            self.by = float(np.clip(self.by + sub_dt * self.bvy, -0.80, 0.80))
            self.bth = _wrap_angle(self.bth + sub_dt * self.bomg)

        self.step_idx += 1
        pos_err = math.hypot(self.gx - self.bx, self.gy - self.by)
        ang_err = abs(_wrap_angle(self.gth - self.bth))
        pose_cov = 0.60 * math.exp(-5.0 * pos_err) + 0.40 * math.exp(-2.2 * ang_err)
        aligned = (pos_err < 0.045) and (ang_err < 0.16)
        done = self.step_idx >= self.max_steps
        return self._get_obs(), pose_cov, done, {
            "pos_err": pos_err,
            "ang_err": ang_err,
            "success": aligned,
        }


@register_task
class DexPushTTask(BaseTask):
    name = "dex_pusht"
    track = "dex"
    domain = "Non-Prehensile Contact Push-T"
    policy_class = "Policy"
    target_latency_ms = 0.35
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs, step) -> np.ndarray` (shape (2,) in [-1,1]: "
        "[vx_cmd, vy_cmd]). obs = [px, py, pvx, pvy, bx, by, cos(bth), sin(bth), gx, gy, cos(gth), sin(gth)]. "
        "T-block has 4 local disks: (0,-0.14), (0,0), (-0.12,0.11), (0.12,0.11)."
    )
    kit = (
        "HeuristicKit [Non-Prehensile Push-T]:\n"
        "1. Desired push point lies BEHIND the T-block opposite the goal vector `d = (gx - bx, gy - by)`, shifted laterally "
        "by lever-arm `offset_perp ~ clip(k_rot * wrap(gth - bth), -0.14, 0.14)` so pushing translates & rotates simultaneously!\n"
        "2. Orbiting / Repositioning: if fingertip `(px, py)` is on the WRONG side of the T-block (between block and goal), "
        "detour tangentially around the T-block at safe radius ~0.26 instead of plowing straight through it!\n"
        "3. When orientation error is huge (`|ang_err| > 0.9`), push a crossbar wing/stem tangentially to spin in-place first."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("mean_pos_err", 1.0) > 0.15:
            hints.append("High position error: orbit around the T-block to approach from behind `-(goal - block)` without knocking it away.")
        if diag.get("mean_ang_err_rad", 3.0) > 0.45:
            hints.append("High orientation error: offset push point perpendicular to push axis (or push crossbar wing) to induce corrective torque.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        per_seed, pos_errs, ang_errs = [], [], []
        succs, steps, elapsed = 0, 0, 0.0

        for seed in seeds:
            env = DexPushTEnv(seed=seed, ood=ood)
            obs = env.reset()
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"dt": env.dt, "max_steps": env.max_steps})

            ep_ret = 0.0
            info: dict[str, Any] = {"pos_err": 1.0, "ang_err": 3.14, "success": False}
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

            final_cov = 0.60 * math.exp(-7.0 * info["pos_err"]) + 0.40 * math.exp(-3.0 * info["ang_err"])
            score = float(np.clip(0.45 * (ep_ret / env.max_steps * 100.0) + 37.0 * final_cov + (18.0 if info["success"] else 0.0), 0.0, 100.0))
            per_seed.append(score)
            pos_errs.append(info["pos_err"])
            ang_errs.append(info["ang_err"])
            succs += int(info["success"])

        return TaskEvalResult(
            self.name,
            split,
            float(np.mean(per_seed)),
            per_seed,
            (elapsed / max(steps, 1)) * 1000.0,
            {
                "success_rate": round(succs / len(seeds) * 100.0, 1),
                "mean_pos_err": round(float(np.mean(pos_errs)), 3),
                "mean_ang_err_rad": round(float(np.mean(ang_errs)), 3),
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            },
        )
