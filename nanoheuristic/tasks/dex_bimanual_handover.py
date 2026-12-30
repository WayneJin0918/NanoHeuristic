"""Task D4: dex_bimanual_handover — Bimanual Dynamic Intercept, Handover & Compliant Peg-in-Hole.

Models a 2-arm robotic cell (ALOHA-style):
- Left arm workspace: x in [-1.0, +0.07]; Right arm workspace: x in [-0.07, +1.0].
  Neither arm can cross the workspace divider alone -> mandatory bimanual handover!
- Phase 1: Part slides/moves in Left workspace -> Left arm intercepts & closes gripper.
- Phase 2: Synchronized handover in [-0.07, +0.07] (Right must grasp BEFORE Left releases, or part drops!).
- Phase 3: Right arm inserts peg into a chamfered socket at z=0.0 down to z=-0.12.
  Crucially, `hole_x_est` has calibration error (`+-10mm` ID, `+-38mm` OOD!). Blind vertical insertion
  jams on the rim (`fz_contact` spikes); reading `fx_contact` chamfer force (or compliant spiral/wiggle
  search) guides the peg cleanly into the true socket center!
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

ID_SEEDS = list(range(800, 816))
OOD_SEEDS = list(range(8000, 8024))


class DexBimanualHandoverEnv:
    dt = 0.025
    max_steps = 220
    grasp_r = 0.055
    chamfer_w = 0.052

    def __init__(self, seed: int, ood: bool = False):
        self.rng = r = np.random.default_rng(seed)
        self.ood = ood
        if not ood:
            self.ox0 = float(r.uniform(-0.78, -0.45))
            self.ovx0 = float(r.uniform(0.08, 0.22))
            self.hole_true = float(r.uniform(0.45, 0.72))
            self.calib_err = float(r.uniform(-0.010, 0.010))
            self.hole_tol = 0.014
        else:
            self.ox0 = float(r.uniform(-0.88, -0.38))
            self.ovx0 = float(r.uniform(-0.28, 0.36))
            self.hole_true = float(r.uniform(0.38, 0.80))
            # Larger calibration error -> blind dead-reckoning misses hole_tol (0.008) 85% of the time!
            sign = 1.0 if (seed % 2 == 0) else -1.0
            self.calib_err = sign * float(r.uniform(0.016, 0.040))
            self.hole_tol = 0.009

        self.hole_est = self.hole_true + self.calib_err
        self.reset()

    def reset(self) -> np.ndarray:
        self.step_idx = 0
        self.lx, self.lz, self.lg = -0.55, 0.32, 0.0
        self.rx, self.rz, self.rg = 0.55, 0.32, 0.0
        self.ox, self.oz = self.ox0, 0.05
        self.ovx, self.ovz = self.ovx0, 0.0
        self.held_L = False
        self.held_R = False
        self.ever_handed_over = False
        self.dropped = False
        self.fx_c = 0.0
        self.fz_c = 0.0
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        depth = max(0.0, 0.05 - self.oz) / 0.17  # 0 at table (0.05), ~1.0 at full insert (-0.12)
        return np.array([
            self.lx, self.lz, self.lg,
            self.rx, self.rz, self.rg,
            self.ox, self.oz, self.ovx, self.ovz,
            1.0 if self.held_L else 0.0,
            1.0 if self.held_R else 0.0,
            self.hole_est,
            self.fx_c,
            self.fz_c,
            depth,
        ], dtype=np.float64)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape[0] != 6 or not np.all(np.isfinite(a)):
            a = np.zeros(6, dtype=np.float64)
        a = np.clip(a, -1.0, 1.0)

        v_max = 0.95
        dlx, dlz = self.dt * a[0] * v_max, self.dt * a[1] * v_max
        drx, drz = self.dt * a[3] * v_max, self.dt * a[4] * v_max
        self.lg = 1.0 if a[2] > 0.1 else 0.0
        self.rg = 1.0 if a[5] > 0.1 else 0.0

        # If both grippers hold the part simultaneously, block tearing apart (>0.075 separation)
        next_lx = float(np.clip(self.lx + dlx, -0.95, 0.07))
        next_lz = float(np.clip(self.lz + dlz, 0.02, 0.65))
        next_rx = float(np.clip(self.rx + drx, -0.07, 0.95))
        next_rz = float(np.clip(self.rz + drz, -0.14, 0.65))

        self.lx, self.lz = next_lx, next_lz
        self.rx, self.rz = next_rx, next_rz

        # Grasp acquisition / release
        if self.lg > 0.5 and math.hypot(self.lx - self.ox, self.lz - self.oz) <= self.grasp_r:
            self.held_L = True
        elif self.lg < 0.5:
            self.held_L = False

        if self.rg > 0.5 and math.hypot(self.rx - self.ox, self.rz - self.oz) <= self.grasp_r:
            self.held_R = True
        elif self.rg < 0.5:
            self.held_R = False

        if self.held_L and self.held_R and math.hypot(self.lx - self.rx, self.lz - self.rz) > 0.11:
            # Pulled apart during dual grasp!
            self.held_L = False
            self.held_R = False
            self.dropped = True

        self.fx_c = 0.0
        self.fz_c = 0.0

        if self.held_L and self.held_R:
            self.ox = 0.5 * (self.lx + self.rx)
            self.oz = 0.5 * (self.lz + self.rz)
            self.ovx = self.ovz = 0.0
            self.ever_handed_over = True
        elif self.held_L:
            self.ox, self.oz = self.lx, self.lz
            self.ovx = self.ovz = 0.0
        elif self.held_R:
            self.ever_handed_over = True
            target_ox, target_oz = self.rx, self.rz
            dx_hole = target_ox - self.hole_true
            if target_oz < 0.05:
                if abs(dx_hole) <= self.hole_tol:
                    # Inside socket bore! Smooth insertion down to -0.12
                    self.ox = float(np.clip(target_ox, self.hole_true - self.hole_tol, self.hole_true + self.hole_tol))
                    self.oz = max(-0.12, target_oz)
                    self.fx_c = -12.0 * dx_hole
                    self.fz_c = 0.05
                else:
                    # Hits table or chamfered rim at z = 0.05!
                    self.ox = target_ox
                    self.oz = 0.05
                    self.rz = max(self.rz, 0.04)  # mechanical stop
                    pen_z = max(0.0, 0.05 - target_oz)
                    self.fz_c = min(1.0, 18.0 * pen_z)
                    if abs(dx_hole) <= self.chamfer_w:
                        # Chamfer normal force points TOWARD true hole center (-sign(dx_hole))!
                        self.fx_c = -math.copysign(0.65, dx_hole) * (0.4 + 0.6 * self.fz_c)
                    else:
                        # Flat table outside chamfer: zero lateral cue (need search if way off)
                        self.fx_c = 0.0
            else:
                self.ox, self.oz = target_ox, target_oz
            self.ovx = self.ovz = 0.0
        else:
            # Free part dynamics (on conveyor/table at z=0.05, or falling in mid-air!)
            if self.oz > 0.07:
                self.ovz -= self.dt * 9.81
                self.oz += self.dt * self.ovz
                self.ox += self.dt * self.ovx
                if self.oz <= 0.05:
                    self.oz = 0.05
                    self.dropped = True
            else:
                self.oz = 0.05
                self.ovz = 0.0
                self.ox = float(np.clip(self.ox + self.dt * self.ovx, -0.92, -0.15))
                self.ovx *= 0.985

        self.step_idx += 1
        depth = max(0.0, 0.05 - self.oz) / 0.17  # 0..1
        stage = (
            0.20 * float(self.held_L or self.ever_handed_over)
            + 0.25 * float(self.ever_handed_over)
            + 0.20 * (math.exp(-4.0 * abs(self.ox - self.hole_true)) if self.held_R else 0.0)
            + 0.35 * depth
        )
        if self.dropped:
            stage -= 1.0
        inserted = (not self.dropped) and self.held_R and (self.oz <= -0.105)
        done = self.dropped or inserted or (self.step_idx >= self.max_steps)
        return self._get_obs(), stage, done, {
            "picked_L": self.held_L or self.ever_handed_over,
            "handed_over": self.ever_handed_over,
            "inserted": inserted,
            "dropped": self.dropped,
            "depth": depth,
        }


@register_task
class DexBimanualHandoverTask(BaseTask):
    name = "dex_bimanual_handover"
    track = "dex"
    domain = "Bimanual Handover & Compliant Insert"
    policy_class = "Policy"
    target_latency_ms = 0.30
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs, step) -> np.ndarray` (shape (6,) in [-1,1]: "
        "[vx_L, vz_L, grip_L, vx_R, vz_R, grip_R]). Left x in [-0.95, 0.07], Right x in [-0.07, 0.95]. "
        "obs = [lx, lz, lg, rx, rz, rg, ox, oz, ovx, ovz, held_L, held_R, hole_x_est, fx_contact, fz_contact, depth]."
    )
    kit = (
        "HeuristicKit [Bimanual Handover & Force-Compliant Peg-in-Hole]:\n"
        "1. Intercept: drive Left EE to `(ox + 0.08*ovx, oz)` while pre-positioning Right EE at handover `(0.02, 0.30)`.\n"
        "2. Safe Handover: move Left with part to `(0.0, 0.30)`, close Right (`grip_R=1`), WAIT until `held_R > 0.5`, "
        "then open Left (`grip_L=-1`) and retract Left away (`vx_L=-1`) so dual-grasp doesn't tear!\n"
        "3. Force-Compliant Insertion: move Right above `(hole_x_est + x_corr, 0.12)`, press down gently; when `fz_contact > 0.1`, "
        "integrate chamfer force `x_corr += k_f * fx_contact` (plus small sinusoidal search if `fx_contact == 0`) until peg drops in!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("drop_rate", 0) > 5.0:
            hints.append("Part dropped during handover! Confirm `held_R > 0.5` before releasing `grip_L`, then retract Left immediately.")
        if diag.get("handover_rate", 0) < 85.0:
            hints.append("Handover failing: meet inside overlap zone x in [-0.05, +0.05], z ~ 0.30 within grasp_r=0.055.")
        elif diag.get("insert_success_rate", 0) < 85.0:
            hints.append("Peg jamming on socket rim! Use lateral compliance `dx += k * fx_contact` (and spiral/wiggle when `fz_contact > 0.1, fx_contact == 0`).")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        per_seed = []
        handovers, inserts, drops, steps, elapsed = 0, 0, 0, 0, 0.0

        for seed in seeds:
            env = DexBimanualHandoverEnv(seed=seed, ood=ood)
            obs = env.reset()
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"dt": env.dt, "max_steps": env.max_steps})

            ep_ret = 0.0
            info: dict[str, Any] = {"handed_over": False, "inserted": False, "dropped": False, "depth": 0.0}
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

            if info["inserted"]:
                # Fast clean insertion earns 85..100 based on completion speed!
                speed_bonus = 15.0 * max(0.0, 1.0 - env.step_idx / env.max_steps)
                score = 85.0 + speed_bonus
            else:
                score = float(np.clip(
                    20.0 * float(info.get("picked_L", False))
                    + 25.0 * float(info["handed_over"])
                    + 30.0 * float(info["depth"]),
                    0.0, 75.0,
                ))
            if info["dropped"]:
                score = min(score, 15.0)
            per_seed.append(score)
            handovers += int(info["handed_over"])
            inserts += int(info["inserted"])
            drops += int(info["dropped"])

        return TaskEvalResult(
            self.name,
            split,
            float(np.mean(per_seed)),
            per_seed,
            (elapsed / max(steps, 1)) * 1000.0,
            {
                "handover_rate": round(handovers / len(seeds) * 100.0, 1),
                "insert_success_rate": round(inserts / len(seeds) * 100.0, 1),
                "drop_rate": round(drops / len(seeds) * 100.0, 1),
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            },
        )
