"""Real 3D MuJoCo Anthropomorphic Dexterous Hand Benchmarks (`track = "dex"`).

Powered by `mujoco` + `gymnasium-robotics` (20-to-30 DoF Shadow Dexterous Hand CAD-mesh physics):
1. `adroit_door`     — 28-DoF ShadowHand articulated latch-twisting & door opening (`AdroitHandDoor-v2`)
2. `adroit_hammer`   — 26-DoF ShadowHand hammer pickup, power-grasp & nail driving (`AdroitHandHammer-v2`)
3. `adroit_relocate` — 30-DoF ShadowHand 5-finger sphere caging & 3D goal relocation (`AdroitHandRelocate-v2`)
4. `adroit_pen`      — 24-DoF ShadowHand free-floating pen in-hand 3D twirling (`AdroitHandPen-v2`)
5. `dactyl_block`    — 20-DoF OpenAI Dactyl ShadowHand + 92 tactile sensors 3D cube rotation
                       (`HandManipulateBlockRotateZ_ContinuousTouchSensorsDense-v1`)

Every task enforces strict ID-only optimization vs. blind OOD physical domain shifts
(stiffer door latch/hinge springs, heavier hammer + stiffer nail dry friction, heavier & more
slippery objects) with zero privileged simulator access (`action = policy.act(obs, step)`).
"""

from __future__ import annotations

import math
import time
import warnings
from typing import Any

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

warnings.filterwarnings("ignore", category=DeprecationWarning)
gym.register_envs(gymnasium_robotics)

ID_SEEDS = list(range(100, 108))
OOD_SEEDS = list(range(1000, 1012))


def _quat_angle_diff(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = float(np.clip(abs(np.dot(q1 / (np.linalg.norm(q1) + 1e-9), q2 / (np.linalg.norm(q2) + 1e-9))), 0.0, 1.0))
    return 2.0 * math.acos(dot)


def apply_ood_physics(env: Any, task_name: str, seed: int) -> None:
    """Apply deterministic blind-OOD 3D physical domain shifts to MuJoCo model parameters."""
    rng = np.random.default_rng(seed + 77777)
    m = env.unwrapped.model

    if task_name == "adroit_door":
        for jname in ("door_hinge", "latch"):
            jid = m.joint(jname).id
            m.jnt_stiffness[jid] *= float(rng.uniform(1.8, 2.5))
            dof = m.jnt_dofadr[jid]
            m.dof_damping[dof] *= float(rng.uniform(1.6, 2.3))
        for gid in range(m.ngeom):
            if m.geom_bodyid[gid] in (m.body("door").id, m.body("latch").id):
                m.geom_friction[gid, 0] *= float(rng.uniform(0.65, 0.80))

    elif task_name == "adroit_hammer":
        bid = m.body("Object").id
        m.body_mass[bid] *= float(rng.uniform(1.25, 1.50))
        jid = m.joint("nail_dir").id
        dof = m.jnt_dofadr[jid]
        m.dof_damping[dof] *= float(rng.uniform(1.5, 2.0))
        m.dof_frictionloss[dof] *= float(rng.uniform(1.4, 1.85))

    elif task_name == "adroit_relocate":
        bid = m.body("Object").id
        m.body_mass[bid] *= float(rng.uniform(1.25, 1.50))
        for gid in range(m.ngeom):
            if m.geom_bodyid[gid] == bid:
                m.geom_friction[gid, 0] *= float(rng.uniform(0.65, 0.80))

    elif task_name == "adroit_pen":
        bid = m.body("Object").id
        m.body_mass[bid] *= float(rng.uniform(1.15, 1.35))
        for gid in range(m.ngeom):
            if m.geom_bodyid[gid] == bid:
                m.geom_friction[gid, 0] *= float(rng.uniform(0.70, 0.85))

    elif task_name == "dactyl_block":
        bid = m.body("object").id
        m.body_mass[bid] *= float(rng.uniform(1.25, 1.50))
        for gid in range(m.ngeom):
            if m.geom_bodyid[gid] == bid:
                m.geom_friction[gid, 0] *= float(rng.uniform(0.68, 0.82))

    elif task_name == "loco_hopper":
        bid = m.body("torso").id
        m.body_mass[bid] *= float(rng.uniform(1.22, 1.38))
        for gid in range(m.ngeom):
            m.geom_friction[gid, 0] *= float(rng.uniform(0.70, 0.82))


def flatten_obs(obs: Any) -> np.ndarray:
    if isinstance(obs, dict):
        return np.concatenate([
            np.asarray(obs["observation"], dtype=np.float64),
            np.asarray(obs["achieved_goal"], dtype=np.float64),
            np.asarray(obs["desired_goal"], dtype=np.float64),
        ])
    return np.asarray(obs, dtype=np.float64)


def make_dex_env(task_name: str, env_id: str, ood: bool, seed: int, render_mode: str | None = None) -> tuple[Any, np.ndarray]:
    kwargs: dict[str, Any] = {}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
        kwargs["width"] = 480
        kwargs["height"] = 360
    env = gym.make(env_id, **kwargs)
    if ood:
        apply_ood_physics(env, task_name, seed)
    raw_obs, _ = env.reset(seed=seed)
    return env, flatten_obs(raw_obs)


@register_task
class AdroitDoorTask(BaseTask):
    name = "adroit_door"
    env_id = "AdroitHandDoor-v2"
    track = "dex"
    domain = "28-DoF 3D ShadowHand Door Unlatching"
    policy_class = "Policy"
    target_latency_ms = 0.40
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (28,) in [-1, 1]. Actuators: [0:ARTz, 1:ARRx, 2:ARRy, 3:ARRz, 4:WRJ1, 5:WRJ0, 6..9:FF, "
        "10..13:MF, 14..17:RF, 18..22:LF, 23..27:TH]. obs (39,): [qpos[1:-2](27), latch_pos(27), door_hinge(28), "
        "palm_pos(29:32), handle_pos(32:35), palm_minus_handle(35:38), door_open_flag(38)]. Success: door_hinge >= 1.35."
    )
    kit = (
        "HeuristicKit [28-DoF 3D ShadowHand Door]:\n"
        "1. Phase 1 (Approach Handle): use `palm_minus_handle = obs[35:38]` to drive arm translation `ARTz` (act[0]) "
        "and arm orientation `ARRx, ARRy, ARRz` (act[1:4]) with fingers open until `||palm - handle|| < 0.08`.\n"
        "2. Phase 2 (Grasp & Twist Latch): curl fingers (`FF/MF/RF/LF` flexion joints > 0.6, thumb opposition `TH`) around "
        "handle, then roll arm/wrist (`ARRz` / `ARRx` / `WRJ`) to rotate `latch_pos = obs[27]` past unlatch threshold (~0.5+).\n"
        "3. Phase 3 (Pull Door Open): once latch is depressed, pull `ARTz` backward deeply toward -1.0 while maintaining firm "
        "finger hook so `door_hinge = obs[28]` opens past 1.35 rad (even under stiffer OOD hinge springs!)."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("min_handle_dist_m", 1.0) > 0.12:
            hints.append("Palm never reaches door handle! Map `palm_minus_handle = obs[35:38]` cleanly to arm actuators `act[0:4]`.")
        elif diag.get("max_latch_rad", 0.0) < 0.35:
            hints.append("Handle reached, but latch not twisted! Close fingers firmly onto handle and roll `ARRz`/`WRJ` to depress latch.")
        elif diag.get("success_rate", 0.0) < 85.0:
            hints.append("Latch depressed, but door not pulled past 1.35 rad! Pull `ARTz` backward strongly while keeping fingers hooked.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        per_seed, max_doors, max_latches, min_dists = [], [], [], []
        succs, steps, elapsed = 0, 0, 0.0

        for seed in seeds:
            env, obs = make_dex_env(self.name, self.env_id, ood=ood, seed=seed)
            u = env.unwrapped
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"nu": 28, "max_steps": 200})

            max_door, max_latch, min_d = 0.0, 0.0, 9.0
            first_succ_step = None
            for step in range(200):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(policy.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, per_seed_scores=per_seed, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (28,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected action shape (28,), got {act.shape}")

                raw_obs, _, term, trunc, info = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                door_ang = float(u.data.qpos[u.door_hinge_addrs])
                latch_ang = abs(float(u.data.qpos.ravel()[-1]))
                d_handle = float(np.linalg.norm(obs[35:38]))
                max_door = max(max_door, door_ang)
                max_latch = max(max_latch, latch_ang)
                min_d = min(min_d, d_handle)
                if info.get("success", False) and first_succ_step is None:
                    first_succ_step = step + 1
                if term or trunc:
                    break
            env.close()

            reach_pts = 15.0 * math.exp(-4.0 * max(0.0, min_d - 0.05))
            latch_pts = 15.0 * min(1.0, max_latch / 0.55)
            door_pts = 45.0 * min(1.0, max(0.0, max_door) / 1.35)
            succ_pts = (15.0 + 10.0 * (1.0 - first_succ_step / 200.0)) if first_succ_step is not None else 0.0
            per_seed.append(float(np.clip(reach_pts + latch_pts + door_pts + succ_pts, 0.0, 100.0)))
            succs += int(first_succ_step is not None)
            max_doors.append(max_door)
            max_latches.append(max_latch)
            min_dists.append(min_d)

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {
                "success_rate": round(succs / len(seeds) * 100.0, 1),
                "mean_max_door_rad": round(float(np.mean(max_doors)), 3),
                "max_latch_rad": round(float(np.mean(max_latches)), 3),
                "min_handle_dist_m": round(float(np.mean(min_dists)), 3),
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            },
        )


@register_task
class AdroitHammerTask(BaseTask):
    name = "adroit_hammer"
    env_id = "AdroitHandHammer-v2"
    track = "dex"
    domain = "26-DoF 3D ShadowHand Tool Hammering"
    policy_class = "Policy"
    target_latency_ms = 0.40
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (26,) in [-1, 1]. Actuators: [0:ARRx, 1:ARRy, 2:WRJ1, 3:WRJ0, 4..7:FF, 8..11:MF, 12..15:RF, "
        "16..20:LF, 21..25:TH]. obs (46,): [qp[:-6](27), qv[-6:](6), palm_pos(33:36), hammer_pos(36:39), "
        "hammer_euler(39:42), nail_pos(42:45), nail_impact(45)]. Success: drive nail fully into board!"
    )
    kit = (
        "HeuristicKit [26-DoF 3D ShadowHand Hammer]:\n"
        "1. Phase 1 (Lower & Power-Grasp): pitch `ARRx`/`ARRy`/`WRJ` down onto `hammer_pos = obs[36:39]` with fingers open, "
        "then wrap all 4 fingers (`FF/MF/RF/LF`) + opposing thumb (`TH`) into a tight power grip so hammer never slips!\n"
        "2. Phase 2 (Lift & Aim at Nail): lift `ARRx`/`ARRy` smoothly (`hammer_pos[2] > 0.06`) and align hammer head toward "
        "`nail_pos = obs[42:45]`.\n"
        "3. Phase 3 (Dynamic Strike / Follow-Through): swing wrist & arm firmly into the nail (repeated strikes if needed for "
        "stiffer OOD nails!) until `nail_impact = obs[45]` registers full drive."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("lift_rate", 0.0) < 75.0:
            hints.append("Hammer not lifted consistently! Align palm over `hammer_pos = obs[36:39]` before closing all 5 fingers tightly.")
        elif diag.get("mean_nail_progress_pct", 0.0) < 60.0:
            hints.append("Hammer lifted, but missing or weakly hitting nail! Aim swing trajectory at `nail_pos = obs[42:45]` with strong wrist/arm follow-through.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        per_seed, nail_progs = [], []
        succs, lifts, steps, elapsed = 0, 0, 0, 0.0

        for seed in seeds:
            env, obs = make_dex_env(self.name, self.env_id, ood=ood, seed=seed)
            u = env.unwrapped
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"nu": 26, "max_steps": 200})

            init_nail_d = float(np.linalg.norm(u.data.site_xpos[u.target_obj_site_id] - u.data.site_xpos[u.goal_site_id]))
            min_nail_d = init_nail_d
            min_head_nail = 9.0
            lifted = False
            first_succ = None

            for step in range(200):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(policy.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, per_seed_scores=per_seed, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (26,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected action shape (26,), got {act.shape}")

                raw_obs, _, term, trunc, info = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                hamm_pos = u.data.xpos[u.obj_body_id].ravel()
                head_pos = u.data.site_xpos[u.tool_site_id].ravel()
                nail_pos = u.data.site_xpos[u.target_obj_site_id].ravel()
                goal_pos = u.data.site_xpos[u.goal_site_id].ravel()
                if hamm_pos[2] > 0.045 and head_pos[2] > 0.045:
                    lifted = True
                min_head_nail = min(min_head_nail, float(np.linalg.norm(head_pos - nail_pos)))
                min_nail_d = min(min_nail_d, float(np.linalg.norm(nail_pos - goal_pos)))
                if info.get("success", False) and first_succ is None:
                    first_succ = step + 1
                if term or trunc:
                    break
            env.close()

            prog = max(0.0, 1.0 - max(0.0, min_nail_d - 0.008) / max(init_nail_d - 0.008, 1e-4))
            score = (
                (18.0 if lifted else 0.0)
                + 17.0 * math.exp(-6.0 * max(0.0, min_head_nail - 0.03))
                + 45.0 * prog
                + ((12.0 + 8.0 * (1.0 - first_succ / 200.0)) if first_succ is not None else 0.0)
            )
            per_seed.append(float(np.clip(score, 0.0, 100.0)))
            lifts += int(lifted)
            succs += int(first_succ is not None)
            nail_progs.append(prog * 100.0)

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {
                "success_rate": round(succs / len(seeds) * 100.0, 1),
                "lift_rate": round(lifts / len(seeds) * 100.0, 1),
                "mean_nail_progress_pct": round(float(np.mean(nail_progs)), 1),
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            },
        )


@register_task
class AdroitRelocateTask(BaseTask):
    name = "adroit_relocate"
    env_id = "AdroitHandRelocate-v2"
    track = "dex"
    domain = "30-DoF 3D ShadowHand 5-Finger Relocation"
    policy_class = "Policy"
    target_latency_ms = 0.40
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (30,) in [-1, 1]. Actuators: [0:ARTx, 1:ARTy, 2:ARTz, 3:ARRx, 4:ARRy, 5:ARRz, 6:WRJ1, 7:WRJ0, "
        "8..11:FF, 12..15:MF, 16..19:RF, 20..24:LF, 25..29:TH]. obs (39,): [qpos[:-6](30), palm_minus_obj(30:33), "
        "palm_minus_target(33:36), obj_minus_target(36:39)]. Success: hold ball within 0.10m of 3D target!"
    )
    kit = (
        "HeuristicKit [30-DoF 3D ShadowHand Relocate]:\n"
        "1. Careful Axis Calibration: `obs[0:3]` are current arm `ARTx, ARTy, ARTz` joint positions and `obs[30:33]` is "
        "`palm_pos - obj_pos`! Probe/verify exact sign mapping between `(dx, dy, dz)` and `(ARTx, ARTy, ARTz)`.\n"
        "2. Phase 1 (Hover & Descend): spread fingers open (`act[8:]` open, thumb abducted) and position palm directly over "
        "ball before descending to grasp height so you don't knock the ball off the table!\n"
        "3. Phase 2 (5-Finger Cage & Servo to 3D Target): close all 5 fingers symmetrically around ball, then servo "
        "`obj_minus_target = obs[36:39] -> 0` smoothly with integral trim to hold heavier OOD balls against gravity!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("lift_rate", 0.0) < 70.0:
            hints.append("Ball not picked up! Approach from slightly above with open fingers before closing 5-finger cage; check ARTx/y/z axis signs.")
        elif diag.get("success_rate", 0.0) < 85.0:
            hints.append("Ball picked up, but not held stably at 3D target! Add integral compensation on `obj_minus_target = obs[36:39]` and tighter grip.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        per_seed, min_goal_ds = [], []
        succs, lifts, steps, elapsed = 0, 0, 0, 0.0

        for seed in seeds:
            env, obs = make_dex_env(self.name, self.env_id, ood=ood, seed=seed)
            u = env.unwrapped
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"nu": 30, "max_steps": 200})

            min_palm_d, min_goal_d = 9.0, 9.0
            lifted = False
            succ_steps = 0

            for step in range(200):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(policy.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, per_seed_scores=per_seed, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (30,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected action shape (30,), got {act.shape}")

                raw_obs, _, term, trunc, info = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                obj_z = float(u.data.xpos[u.obj_body_id][2])
                if obj_z > 0.045:
                    lifted = True
                min_palm_d = min(min_palm_d, float(np.linalg.norm(obs[30:33])))
                min_goal_d = min(min_goal_d, float(np.linalg.norm(obs[36:39])))
                if info.get("success", False):
                    succ_steps += 1
                if term or trunc:
                    break
            env.close()

            score = (
                15.0 * math.exp(-5.0 * max(0.0, min_palm_d - 0.04))
                + (15.0 if lifted else 0.0)
                + 40.0 * math.exp(-4.5 * max(0.0, min_goal_d - 0.06))
                + 30.0 * min(1.0, succ_steps / 30.0)
            )
            per_seed.append(float(np.clip(score, 0.0, 100.0)))
            lifts += int(lifted)
            succs += int(succ_steps >= 10)
            min_goal_ds.append(min_goal_d)

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {
                "success_rate": round(succs / len(seeds) * 100.0, 1),
                "lift_rate": round(lifts / len(seeds) * 100.0, 1),
                "mean_min_goal_dist_m": round(float(np.mean(min_goal_ds)), 3),
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            },
        )


@register_task
class AdroitPenTask(BaseTask):
    name = "adroit_pen"
    env_id = "AdroitHandPen-v2"
    track = "dex"
    domain = "24-DoF 3D ShadowHand In-Hand Pen Twirling"
    policy_class = "Policy"
    target_latency_ms = 0.40
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (24,) in [-1, 1]. Actuators: [0:WRJ1, 1:WRJ0, 2..5:FF, 6..9:MF, 10..13:RF, 14..18:LF, 19..23:TH]. "
        "obs (45,): [qpos[:-6](24), obj_pos(24:27), obj_vel(27:33), obj_orien(33:36), desired_orien(36:39), "
        "pos_err(39:42), orien_err(42:45)]. Success: dot(obj_orien, desired_orien) > 0.95 without dropping (obj_z >= 0.075)!"
    )
    kit = (
        "HeuristicKit [24-DoF 3D ShadowHand Pen Twirl]:\n"
        "1. Anti-Drop Tripod Cradle: pen drops immediately (`obj_pos[2] < 0.075`) if fingers open too wide! Maintain a stable "
        "opposing thumb + index/middle/ring cradle first.\n"
        "2. 3D Orientation Decomposition: `torque_axis = cross(obj_orien, desired_orien)` tells you the exact 3D rotation "
        "needed (`obs[33:36]` vs `obs[36:39]`). Combine wrist pitch/yaw (`WRJ1, WRJ0`) with differential thumb-vs-finger "
        "rolling/abduction (`FFJ3/MFJ3` + `THJ4/THJ1`) and angular-velocity damping (`obs[30:33]`)."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("drop_rate", 0.0) > 20.0:
            hints.append("High pen drop rate (`obj_z < 0.075`)! Tighten thumb-opposition + middle/ring finger cradle before twirling.")
        if diag.get("mean_best_cos_sim", 0.0) < 0.92:
            hints.append("Insufficient 3D orientation alignment: map `cross(obj_orien, desired_orien)` onto wrist `WRJ0/1` + differential finger/thumb rolling.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        per_seed, best_sims = [], []
        succs, drops, steps, elapsed = 0, 0, 0, 0.0

        for seed in seeds:
            env, obs = make_dex_env(self.name, self.env_id, ood=ood, seed=seed)
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"nu": 24, "max_steps": 200})

            best_sim = float(np.dot(obs[33:36], obs[36:39]))
            final_sim = best_sim
            succ_steps, alive_steps = 0, 0
            dropped = False

            for step in range(200):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(policy.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, per_seed_scores=per_seed, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (24,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected action shape (24,), got {act.shape}")

                raw_obs, _, term, trunc, info = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                if obs[26] < 0.075:
                    dropped = True
                    break
                alive_steps += 1
                sim = float(np.dot(obs[33:36], obs[36:39]))
                final_sim = sim
                best_sim = max(best_sim, sim)
                if info.get("success", False):
                    succ_steps += 1
                if term or trunc:
                    break
            env.close()

            surv_pts = 20.0 * (alive_steps / 200.0)
            align_pts = 45.0 * (max(0.0, 0.5 * best_sim + 0.5 * final_sim) ** 3)
            hold_pts = 35.0 * min(1.0, succ_steps / 25.0)
            score = surv_pts + align_pts + hold_pts
            if dropped:
                score *= 0.45
            per_seed.append(float(np.clip(score, 0.0, 100.0)))
            drops += int(dropped)
            succs += int(succ_steps >= 10)
            best_sims.append(best_sim)

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {
                "success_rate": round(succs / len(seeds) * 100.0, 1),
                "drop_rate": round(drops / len(seeds) * 100.0, 1),
                "mean_best_cos_sim": round(float(np.mean(best_sims)), 3),
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            },
        )


@register_task
class DactylBlockTask(BaseTask):
    name = "dactyl_block"
    env_id = "HandManipulateBlockRotateZ_ContinuousTouchSensorsDense-v1"
    track = "dex"
    domain = "20-DoF OpenAI Dactyl Tactile Cube Rotation"
    policy_class = "Policy"
    target_latency_ms = 0.40
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (20,) in [-1, 1]. Actuators: [0:WRJ1, 1:WRJ0, 2..4:FF(J3,J2,J1), 5..7:MF, 8..10:RF, "
        "11..14:LF(J4,J3,J2,J1), 15..19:TH(J4,J3,J2,J1,J0)]. Flattened obs (167,): [hand_qpos_qvel_obj(61), "
        "touch_sensors_92(61:153), achieved_pos_quat(153:160), desired_pos_quat(160:167)]. Rotate cube around Z to target quat!"
    )
    kit = (
        "HeuristicKit [20-DoF OpenAI Dactyl Tactile Cube RotateZ]:\n"
        "1. Signed Z-Yaw Error from Quaternions: extract `q_ach = obs[156:160]` (`[w,x,y,z]`) and `q_des = obs[163:167]`; "
        "compute relative quaternion `q_err = q_des * conj(q_ach)` so signed Z rotation angle is `2 * atan2(q_err_z, q_err_w)`!\n"
        "2. Finger-Gaiting Cycle on Palm: palm faces upward cradling the cube! Coordinate cyclic thumb (`THJ4/THJ1`) + "
        "index/little abduction (`FFJ3, MFJ3, RFJ3, LFJ4/3`) push-and-retract strokes while keeping cube centered on palm, "
        "using the 92 tactile touch channels (`obs[61:153]`) to confirm contact before sweeping!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("drop_rate", 0.0) > 15.0:
            hints.append("Cube falling off Dactyl palm! Cup outer fingers (`LF/RF/TH`) inward slightly to form a protective rim.")
        if diag.get("mean_rot_progress_pct", 0.0) < 60.0:
            hints.append("Low Z-rotation progress: compute signed Z angle from `achieved_quat = obs[156:160]` & `desired_quat = obs[163:167]` and cycle thumb + finger abduction gait.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        per_seed, rot_progs = [], []
        succs, drops, steps, elapsed = 0, 0, 0, 0.0

        for seed in seeds:
            env, obs = make_dex_env(self.name, self.env_id, ood=ood, seed=seed)
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"nu": 20, "max_steps": 100})

            init_ang = max(0.15, _quat_angle_diff(obs[156:160], obs[163:167]))
            min_ang = init_ang
            final_ang = init_ang
            dropped = False
            ever_succ = False

            for step in range(100):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(policy.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, per_seed_scores=per_seed, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (20,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected action shape (20,), got {act.shape}")

                raw_obs, _, term, trunc, info = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                ang = _quat_angle_diff(obs[156:160], obs[163:167])
                pos_d = float(np.linalg.norm(obs[153:156] - obs[160:163]))
                if obs[155] < 0.10 or pos_d > 0.12:
                    dropped = True
                    break
                final_ang = ang
                min_ang = min(min_ang, ang)
                if float(info.get("is_success", 0.0)) > 0.5 or ang < 0.12:
                    ever_succ = True
                if term or trunc:
                    break
            env.close()

            prog = max(0.0, 1.0 - max(0.0, (0.5 * min_ang + 0.5 * final_ang) - 0.08) / max(init_ang - 0.08, 1e-4))
            score = (18.0 if not dropped else 0.0) + 57.0 * prog + (25.0 if ever_succ else 0.0)
            if dropped:
                score *= 0.4
            per_seed.append(float(np.clip(score, 0.0, 100.0)))
            drops += int(dropped)
            succs += int(ever_succ)
            rot_progs.append(prog * 100.0)

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {
                "success_rate": round(succs / len(seeds) * 100.0, 1),
                "drop_rate": round(drops / len(seeds) * 100.0, 1),
                "mean_rot_progress_pct": round(float(np.mean(rot_progs)), 1),
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            },
        )


@register_task
class LocoHopperTask(BaseTask):
    name = "loco_hopper"
    env_id = "Hopper-v5"
    track = "dex"
    domain = "3D MuJoCo Raibert Agile Single-Leg Hopping"
    policy_class = "Policy"
    target_latency_ms = 0.25
    interface_hint = (
        "Define `class Policy` with `act(self, obs: np.ndarray, step: int) -> np.ndarray` of shape (3,) in [-1, 1] "
        "(torques: [thigh, leg, foot]). obs (11,): [z, pitch, thigh, leg, foot, vx, vz, vpitch, vthigh, vleg, vfoot]. "
        "Hop forward swiftly without falling (even under +30% torso mass & slippery OOD floor)!"
    )
    kit = (
        "HeuristicKit [Raibert 3-Part Hopping Symmetry]:\n"
        "1. Detect Stance vs Flight from `(z, vz)`: in flight (`z > 1.24` or rising fast), swing thigh toward Raibert "
        "neutral foot-placement `th_des ~ -pitch + k_v * (vx - v_des)` so landing decelerates/accelerates symmetrically!\n"
        "2. During compression/push-off stance (`z < 1.23` and `vz >= -0.25`), extend knee (`leg -> 0`) & push ankle (`foot`) "
        "strongly while stabilizing torso pitch via hip reaction torque!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("mean_alive_steps", 0.0) < 180.0:
            hints.append("Hopper falling early! Use Raibert forward-speed foot placement (`thigh ~ k_v*(vx - v_target)`) in flight.")
        elif diag.get("mean_vx", 0.0) < 1.6:
            hints.append("Hopper surviving in place, but slow forward speed! Bias neutral foot-placement slightly backward and boost ankle push-off.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        seeds = ID_SEEDS if split == "id" else OOD_SEEDS
        ood = split == "ood"
        per_seed, alives, vxs = [], [], []
        steps, elapsed = 0, 0.0

        for seed in seeds:
            env, obs = make_dex_env(self.name, self.env_id, ood=ood, seed=seed)
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"nu": 3, "max_steps": 300})

            ep_ret, alive, sum_vx = 0.0, 0, 0.0
            for step in range(300):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(policy.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, per_seed_scores=per_seed, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (3,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected action shape (3,), got {act.shape}")

                raw_obs, rew, term, trunc, _ = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                ep_ret += float(rew)
                alive += 1
                sum_vx += float(obs[5])
                if term or trunc:
                    break
            env.close()

            per_seed.append(float(np.clip(ep_ret / 825.0 * 100.0, 0.0, 100.0)))
            alives.append(float(alive))
            vxs.append(sum_vx / max(alive, 1))

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {
                "mean_alive_steps": round(float(np.mean(alives)), 1),
                "mean_vx": round(float(np.mean(vxs)), 3),
                "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]],
            },
        )
