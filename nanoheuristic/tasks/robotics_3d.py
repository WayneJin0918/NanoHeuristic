"""Real 3D MuJoCo Whole-Body, Household Arm & Dexterous Robotics Arenas vs. Trained [256, 256] PyTorch Neural Policies (`track = "robotics"`).

9 Hardcore 3D MuJoCo Embodied Physics Benchmarks:
1. `franka_kitchen`  — 9-DoF 3D Franka Emika Panda 3-Appliance Multi-Task Kitchen (`Microwave` + `Kettle` + `Slide Cabinet`)
2. `ant_maze_nav`    — 8-DoF 3D Quadruped Walled-Labyrinth U-Maze Navigation (`AntMaze_UMazeDense-v5`, Cross-Wall U-Turn OOD)
3. `humanoid_run`    — 17-DoF 3D `Humanoid-v5` (348-D obs) bipedal walk-to-sprint under 25N 3D torso push OOD
4. `cheetah_sprint`  — 6-DoF `HalfCheetah-v5` high-speed bounding gallop under +30% payload & slippery floor OOD
5. `walker_biped`    — 6-DoF `Walker2d-v5` dynamic bipedal running under +30% payload & slippery floor OOD
6. `adroit_door`     — 28-DoF 3D ShadowHand articulated latch twisting & door opening (`2.2x` stiff hinge/latch OOD)
7. `adroit_hammer`   — 26-DoF 3D ShadowHand hammer pickup, power-grasp & nail driving (`1.4x` heavy hammer OOD)
8. `adroit_relocate` — 30-DoF 3D ShadowHand 5-finger sphere caging & 3D goal relocation (`1.4x` heavy slippery ball OOD)
9. `dactyl_tactile`  — 20-DoF OpenAI Dactyl ShadowHand + 92 tactile pads 3D cube rotation (`1.4x` heavy slippery cube OOD)
"""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path
from typing import Any

import gymnasium as gym
import gymnasium_robotics
import numpy as np

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

warnings.filterwarnings("ignore", category=DeprecationWarning)
gym.register_envs(gymnasium_robotics)

ID_SEEDS = list(range(100, 108))
OOD_SEEDS = list(range(1000, 1012))
_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_NN_POL_CACHE: dict[str, np.ndarray] | None = None


def quat_angle_diff(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = float(np.clip(abs(np.dot(q1 / (np.linalg.norm(q1) + 1e-9), q2 / (np.linalg.norm(q2) + 1e-9))), 0.0, 1.0))
    return 2.0 * math.acos(dot)


def get_mj_model_data(env: Any) -> tuple[Any, Any]:
    """Extract underlying MuJoCo `(model, data)` across direct envs and hierarchical wrappers (`AntMaze`)."""
    u = env.unwrapped
    if hasattr(u, "model") and hasattr(u, "data"):
        return u.model, u.data
    au = u.ant_env.unwrapped
    return au.model, au.data


def flatten_obs(obs: Any) -> np.ndarray:
    if isinstance(obs, dict):
        if isinstance(obs.get("achieved_goal"), dict):
            return np.asarray(obs["observation"], dtype=np.float64)
        return np.concatenate([
            np.asarray(obs["observation"], dtype=np.float64),
            np.asarray(obs["achieved_goal"], dtype=np.float64),
            np.asarray(obs["desired_goal"], dtype=np.float64),
        ])
    return np.asarray(obs, dtype=np.float64)


def apply_ood_physics(env: Any, task_name: str, seed: int) -> dict[str, float]:
    """Apply deterministic blind-OOD 3D physical domain shifts; returns push/goal metadata if any."""
    rng = np.random.default_rng(seed + 77777)
    m, _ = get_mj_model_data(env)

    if task_name == "franka_kitchen":
        for jn in ("microwave", "slide_cabinet"):
            dof = m.jnt_dofadr[m.joint(jn).id]
            m.dof_damping[dof] *= float(rng.uniform(2.2, 2.9))
            m.dof_frictionloss[dof] = max(0.5, float(m.dof_frictionloss[dof])) * float(rng.uniform(1.8, 2.5))
        m.body_mass[m.body("kettle").id] *= float(rng.uniform(1.4, 1.8))
    elif task_name == "ant_maze_nav":
        m.body_mass[1] *= float(rng.uniform(1.18, 1.32))
        for gid in range(m.ngeom):
            m.geom_friction[gid, 0] *= float(rng.uniform(0.74, 0.85))
    elif task_name == "adroit_door":
        for jname in ("door_hinge", "latch"):
            jid = m.joint(jname).id
            m.jnt_stiffness[jid] *= float(rng.uniform(1.8, 2.5))
            m.dof_damping[m.jnt_dofadr[jid]] *= float(rng.uniform(1.6, 2.3))
        for gid in range(m.ngeom):
            if m.geom_bodyid[gid] in (m.body("door").id, m.body("latch").id):
                m.geom_friction[gid, 0] *= float(rng.uniform(0.65, 0.80))
    elif task_name == "adroit_hammer":
        bid = m.body("Object").id
        m.body_mass[bid] *= float(rng.uniform(1.25, 1.50))
        dof = m.jnt_dofadr[m.joint("nail_dir").id]
        m.dof_damping[dof] *= float(rng.uniform(1.5, 2.0))
        m.dof_frictionloss[dof] *= float(rng.uniform(1.4, 1.85))
    elif task_name == "adroit_relocate":
        bid = m.body("Object").id
        m.body_mass[bid] *= float(rng.uniform(1.25, 1.50))
        for gid in range(m.ngeom):
            if m.geom_bodyid[gid] == bid:
                m.geom_friction[gid, 0] *= float(rng.uniform(0.65, 0.80))
    elif task_name == "dactyl_tactile":
        bid = m.body("object").id
        m.body_mass[bid] *= float(rng.uniform(1.25, 1.50))
        for gid in range(m.ngeom):
            if m.geom_bodyid[gid] == bid:
                m.geom_friction[gid, 0] *= float(rng.uniform(0.68, 0.82))
    elif task_name in ("cheetah_sprint", "walker_biped"):
        m.body_mass[1] *= float(rng.uniform(1.22, 1.38))
        for gid in range(m.ngeom):
            m.geom_friction[gid, 0] *= float(rng.uniform(0.68, 0.82))
    elif task_name == "humanoid_run":
        return {"push_ang": float(rng.uniform(0.0, 2.0 * math.pi)), "push_mag": float(rng.uniform(18.0, 26.0))}
    return {}


def make_robotics_env(task_name: str, env_id: str, ood: bool, seed: int) -> tuple[Any, np.ndarray, dict[str, float]]:
    if task_name == "franka_kitchen":
        env = gym.make(env_id, tasks_to_complete=["microwave", "kettle", "slide cabinet"])
    else:
        env = gym.make(env_id)
    meta = apply_ood_physics(env, task_name, seed) if ood else {}
    raw_obs, _ = env.reset(seed=seed)
    if task_name == "ant_maze_nav" and ood:
        rng = np.random.default_rng(seed + 88888)
        sy = float(raw_obs["achieved_goal"][1])
        gx = float(rng.uniform(-4.2, -1.2))
        gy = float(rng.uniform(-4.3, -3.5)) if sy >= 0.0 else float(rng.uniform(3.5, 4.3))
        new_goal = np.array([gx, gy], dtype=np.float64)
        env.unwrapped.goal = new_goal
        raw_obs["desired_goal"] = new_goal.copy()
        m, d_mj = get_mj_model_data(env)
        for bid in range(m.nbody):
            if "target" in (m.body(bid).name or ""):
                m.body_pos[bid, 0], m.body_pos[bid, 1] = gx, gy
        for sid in range(m.nsite):
            if "target" in (m.site(sid).name or ""):
                m.site_pos[sid, 0], m.site_pos[sid, 1] = gx, gy
        for gid in range(m.ngeom):
            if "target" in (m.geom(gid).name or ""):
                m.geom_pos[gid, 0], m.geom_pos[gid, 1] = gx, gy
        import mujoco
        mujoco.mj_forward(m, d_mj)
    return env, flatten_obs(raw_obs), meta


def make_robotics_nn_policy(task_name: str) -> Any:
    """Load the real trained [256, 256] PyTorch Neural Policy weights for live MuJoCo 3D duel rendering!"""
    global _NN_POL_CACHE
    if _NN_POL_CACHE is None:
        with np.load(_DATA_DIR / "robotics_nn_policies.npz") as z:
            _NN_POL_CACHE = {k: z[k] for k in z.files}
    w = _NN_POL_CACHE
    mu, sd = w[f"{task_name}_mu"], w[f"{task_name}_sd"]
    w1, b1 = w[f"{task_name}_w1"], w[f"{task_name}_b1"]
    w2, b2 = w[f"{task_name}_w2"], w[f"{task_name}_b2"]
    w3, b3 = w[f"{task_name}_w3"], w[f"{task_name}_b3"]
    max_st = {
        "franka_kitchen": 280, "ant_maze_nav": 700,
        "adroit_door": 200, "adroit_hammer": 250, "adroit_relocate": 200, "dactyl_tactile": 100,
    }.get(task_name, 400)
    per = {"cheetah_sprint": 6.0, "dactyl_tactile": 7.5, "ant_maze_nav": 10.0}.get(task_name, 22.0)
    lim = 0.4 if task_name == "humanoid_run" else 1.0

    class _TrainedNNPolicy:
        def reset(self, info: dict | None = None) -> None:
            pass

        def act(self, obs: np.ndarray, step: int) -> np.ndarray:
            f = np.concatenate([obs, [math.sin(2.0 * math.pi * step / per), math.cos(2.0 * math.pi * step / per), step / max_st]]).astype(np.float32)
            fn = (f - mu) / sd
            z1 = w1 @ fn + b1
            h1 = z1 / (1.0 + np.exp(-np.clip(z1, -20.0, 20.0)))
            z2 = w2 @ h1 + b2
            h2 = z2 / (1.0 + np.exp(-np.clip(z2, -20.0, 20.0)))
            return (np.tanh(w3 @ h2 + b3) * lim).astype(np.float64)

    return _TrainedNNPolicy()


class _MuJoCoRoboticsTask(BaseTask):
    track = "robotics"
    policy_class = "Policy"
    env_id: str = ""
    max_steps: int = 200
    act_dim: int = 6
    act_limit: float = 1.0
    norm_return: float = 1000.0

    def _eval_locomotion(self, module: Any, split: str) -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        ood = split == "ood"
        seeds = OOD_SEEDS if ood else ID_SEEDS
        per_seed, raw_rets, surv_steps = [], [], []
        steps, elapsed = 0, 0.0

        for seed in seeds:
            env, obs, meta = make_robotics_env(self.name, self.env_id, ood=ood, seed=seed)
            u = env.unwrapped
            pol = cls()
            if hasattr(pol, "reset"):
                pol.reset({"nu": self.act_dim, "max_steps": self.max_steps})
            tot_rew, ep_st = 0.0, 0
            for step in range(self.max_steps):
                if self.name == "humanoid_run" and ood:
                    if 80 <= step <= 100 or 210 <= step <= 230:
                        u.data.xfrc_applied[1, 0] = meta["push_mag"] * math.cos(meta["push_ang"])
                        u.data.xfrc_applied[1, 1] = meta["push_mag"] * math.sin(meta["push_ang"])
                    else:
                        u.data.xfrc_applied[1, :3] = 0.0
                t0 = time.perf_counter()
                try:
                    act = np.asarray(pol.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                ep_st += 1
                if act.shape != (self.act_dim,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected action ({self.act_dim},), got {act.shape}")
                raw_obs, rew, term, trunc, _ = env.step(np.clip(act, -self.act_limit, self.act_limit))
                obs = flatten_obs(raw_obs)
                tot_rew += float(rew)
                if term or trunc:
                    break
            env.close()
            raw_rets.append(tot_rew)
            surv_steps.append(ep_st)
            per_seed.append(float(np.clip((tot_rew / self.norm_return) * 100.0, 0.0, 100.0)))

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {"mean_raw_return": round(float(np.mean(raw_rets)), 1), "mean_survival_steps": round(float(np.mean(surv_steps)), 1)},
        )


@register_task
class HumanoidRunTask(_MuJoCoRoboticsTask):
    name = "humanoid_run"
    env_id = "Humanoid-v5"
    domain = "17-DoF 3D Humanoid Walk-to-Sprint vs 160K-Param Neural Policy"
    max_steps = 400
    act_dim = 17
    act_limit = 0.4
    norm_return = 3500.0
    target_latency_ms = 0.35
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (17,) in [-0.4, 0.4]. `obs` is (348,): [z(0), quat_wxyz(1:5), q(5:22), v_xyz_w_xyz(22:28), dq(28:45), ...]. "
        "OOD injects 25-Newton 3D external torso shoves during sprinting!"
    )
    kit = (
        "HeuristicKit [17-DoF 3D Humanoid — Newton's 3rd Law Weight-Bearing Hip Reaction]:\n"
        "1. Extract torso quaternion `(roll, pitch, yaw)` and phase-lock left/right leg stance weight `support`.\n"
        "2. Apply `_support_torque(servo, balance, reaction)`: distribute missing torso roll/pitch/yaw reaction torque "
        "`(332*roll + 49*wx, 276*(pitch-lean) + 11*wy)` across the weight-bearing hip while the swing foot steps "
        "outward/forward (`0.27*vy`, `reach*vx`) to catch 25N 3D shoves!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("mean_survival_steps", 0) < 350:
            return ["Humanoid toppled early! Distribute torso roll/pitch reaction torque onto the weight-bearing stance hip and step swing foot toward lateral velocity `vy`."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        return self._eval_locomotion(module, split)


@register_task
class CheetahSprintTask(_MuJoCoRoboticsTask):
    name = "cheetah_sprint"
    env_id = "HalfCheetah-v5"
    domain = "HalfCheetah-v5 High-Speed Bounding Gallop vs 73K-Param Neural Policy"
    max_steps = 400
    act_dim = 6
    act_limit = 1.0
    norm_return = 1150.0
    target_latency_ms = 0.25
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (6,) in [-1, 1] (`[bthigh, bshin, bfoot, fthigh, fshin, ffoot]`). `obs` is (17,): `[z, pitch, q(6), vx, vz, omega, dq(6)]`. "
        "OOD adds +30% torso payload & slippery 0.72x floor."
    )
    kit = (
        "HeuristicKit [HalfCheetah-v5 High-Speed 300ms Bounding Gallop]:\n"
        "1. Cycle a rapid 6-step (`300 ms`) hind-then-front bounding gallop (`step % 6`) rather than a slow sine wave.\n"
        "2. Compensate 30ms-ahead torso pitch `lean = pitch + 0.03*spin` and hip compression `rear/front = max(0, -height +- 0.52*lean)`."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("mean_raw_return", 0) < 800:
            return ["Low sprint velocity: use a 6-step (`300 ms`) alternating hind/front bounding cycle with pitch & hip-compression feedback."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        return self._eval_locomotion(module, split)


@register_task
class WalkerBipedTask(_MuJoCoRoboticsTask):
    name = "walker_biped"
    env_id = "Walker2d-v5"
    domain = "Walker2d-v5 Foot-Clearance Bipedal Runner vs 73K-Param Neural Policy"
    max_steps = 400
    act_dim = 6
    act_limit = 1.0
    norm_return = 2400.0
    target_latency_ms = 0.25
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (6,) in [-1, 1] (`[r_hip, r_knee, r_ankle, l_hip, l_knee, l_ankle]`). `obs` is (17,). "
        "OOD adds +30% torso payload & slippery 0.72x floor."
    )
    kit = (
        "HeuristicKit [Walker2d-v5 Geometric Foot-Clearance Reflex]:\n"
        "1. Estimate ground contact `load = clip(1 - 8*gap, 0, 1)` directly from forward kinematics `heel = z - 0.2*cos(pitch) - 0.45*cos(thigh) - 0.5*cos(shin)`.\n"
        "2. Time stride transitions via opposite-leg crossover `lead = tanh(3*(reach - reach[::-1]))` — zero open-loop clock drift on slippery OOD ground!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("mean_survival_steps", 0) < 350:
            return ["Biped stumbled: compute kinematic heel clearance `load` and couple stance pitch recovery with opposite-leg `reach[::-1]`."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        return self._eval_locomotion(module, split)


@register_task
class AdroitDoorTask(_MuJoCoRoboticsTask):
    name = "adroit_door"
    env_id = "AdroitHandDoor-v2"
    domain = "28-DoF 3D ShadowHand Door Unlatching vs 84K-Param Neural Policy"
    max_steps = 200
    act_dim = 28
    target_latency_ms = 0.40
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (28,) in [-1, 1]. `obs` (39,): `[qpos(27), latch(27), hinge(28), palm(29:32), handle(32:35), palm-handle(35:38), open(38)]`. "
        "OOD makes latch & door hinge springs `2.2x` stiffer!"
    )
    kit = (
        "HeuristicKit [28-DoF ShadowHand Door — Closed-Loop Moore Contact State Machine]:\n"
        "1. Gate transitions on physical `latch >= 1.2` and `hinge` velocity rather than fixed step timers.\n"
        "2. Add integral arm force compensation + arc-following pull trajectory to overcome `2.2x` stiffer OOD hinge springs!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("max_latch_rad", 0) < 0.4:
            return ["Handle not unlatched: close fingers onto handle and roll wrist/arm `ARRz` past latch threshold."]
        if diag.get("success_rate", 0) < 85:
            return ["Door stalled against stiff hinge spring: add integral force trim and arc-pull handoff."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        ood = split == "ood"
        seeds = OOD_SEEDS if ood else ID_SEEDS
        per_seed, max_doors, max_latches = [], [], []
        succs, steps, elapsed = 0, 0, 0.0
        for seed in seeds:
            env, obs, _ = make_robotics_env(self.name, self.env_id, ood=ood, seed=seed)
            u = env.unwrapped
            pol = cls()
            if hasattr(pol, "reset"):
                pol.reset({"nu": 28, "max_steps": 200})
            max_door, max_latch, min_d, first_succ = 0.0, 0.0, 9.0, None
            for step in range(200):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(pol.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (28,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected (28,), got {act.shape}")
                raw_obs, _, term, trunc, info = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                max_door = max(max_door, float(u.data.qpos[u.door_hinge_addrs]))
                max_latch = max(max_latch, abs(float(u.data.qpos.ravel()[-1])))
                min_d = min(min_d, float(np.linalg.norm(obs[35:38])))
                if info.get("success", False) and first_succ is None:
                    first_succ = step + 1
                if term or trunc:
                    break
            env.close()
            sc = (
                15.0 * math.exp(-4.0 * max(0.0, min_d - 0.05))
                + 15.0 * min(1.0, max_latch / 0.55)
                + 45.0 * min(1.0, max(0.0, max_door) / 1.35)
                + ((15.0 + 10.0 * (1.0 - first_succ / 200.0)) if first_succ else 0.0)
            )
            per_seed.append(float(np.clip(sc, 0.0, 100.0)))
            succs += int(first_succ is not None)
            max_doors.append(max_door)
            max_latches.append(max_latch)
        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {"success_rate": round(succs / len(seeds) * 100.0, 1), "mean_door_rad": round(float(np.mean(max_doors)), 3), "max_latch_rad": round(float(np.mean(max_latches)), 3)},
        )


@register_task
class AdroitHammerTask(_MuJoCoRoboticsTask):
    name = "adroit_hammer"
    env_id = "AdroitHandHammer-v2"
    domain = "26-DoF 3D ShadowHand Tool Hammering vs 85K-Param Neural Policy"
    max_steps = 250
    act_dim = 26
    target_latency_ms = 0.40
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (26,) in [-1, 1]. `obs` (46,): `[qpos(26), nail_in(26), ..., palm(33:36), hammer(36:39), euler(39:42), nail(42:45)]`. "
        "OOD adds `1.4x` heavy hammer & `1.8x` stiff dry-friction nail!"
    )
    kit = (
        "HeuristicKit [26-DoF ShadowHand Hammer — Forward-Kinematics Tool-Head Strike]:\n"
        "1. Compute 3D hammer-head strike point from handle `pos + R(euler) @ [-0.20, 0, -0.04]`.\n"
        "2. Gate strike swing on finger wrap `sum(flex) > 2.1` and repeat multi-strike loop until `nail_q >= 0.085`!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("success_rate", 0) < 85:
            return ["Nail not driven fully under 1.8x OOD friction: compute 3D hammer-head offset via `euler` and cycle multi-strike wrist snap."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        ood = split == "ood"
        seeds = OOD_SEEDS if ood else ID_SEEDS
        per_seed, succs, steps, elapsed = [], 0, 0, 0.0
        for seed in seeds:
            env, obs, _ = make_robotics_env(self.name, self.env_id, ood=ood, seed=seed)
            u = env.unwrapped
            pol = cls()
            if hasattr(pol, "reset"):
                pol.reset({"nu": 26, "max_steps": 250})
            max_nail, min_tn, first_succ = 0.0, 9.0, None
            for step in range(250):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(pol.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (26,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected (26,), got {act.shape}")
                raw_obs, _, term, trunc, info = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                max_nail = max(max_nail, float(obs[26]))
                min_tn = min(min_tn, float(np.linalg.norm(u.data.site_xpos[u.tool_site_id] - u.data.site_xpos[u.target_obj_site_id])))
                if info.get("success", False) and first_succ is None:
                    first_succ = step + 1
                if term or trunc:
                    break
            env.close()
            sc = (
                15.0 * math.exp(-4.5 * max(0.0, min_tn - 0.04))
                + 60.0 * min(1.0, max(0.0, max_nail) / 0.09)
                + ((15.0 + 10.0 * (1.0 - first_succ / 250.0)) if first_succ else 0.0)
            )
            per_seed.append(float(np.clip(sc, 0.0, 100.0)))
            succs += int(first_succ is not None)
        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {"success_rate": round(succs / len(seeds) * 100.0, 1)},
        )


@register_task
class AdroitRelocateTask(_MuJoCoRoboticsTask):
    name = "adroit_relocate"
    env_id = "AdroitHandRelocate-v2"
    domain = "30-DoF 3D ShadowHand Sphere Relocation vs 85K-Param Neural Policy"
    max_steps = 200
    act_dim = 30
    target_latency_ms = 0.40
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (30,) in [-1, 1]. `obs` (39,): `[qpos(30), palm-obj(30:33), palm-target(33:36), obj-target(36:39)]`. "
        "OOD makes sphere `1.4x` heavier & `0.72x` more slippery!"
    )
    kit = (
        "HeuristicKit [30-DoF ShadowHand Relocate — Exact Arm Equilibrium + Integral Gravity Trim]:\n"
        "1. Cancel internal arm spring bias (`u_eq = 0.4*q`) and cage sphere with full 5-finger Eigengrasp opposition.\n"
        "2. Servo `-obj_minus_target` with integral Z gravity trim + auto-regrasp reflex if sphere slips!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("success_rate", 0) < 85:
            return ["Heavy slippery sphere dropped or sagged below target: add `0.4*q` arm bias cancellation + integral Z trim + drop re-grasp."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        ood = split == "ood"
        seeds = OOD_SEEDS if ood else ID_SEEDS
        per_seed, succs, steps, elapsed = [], 0, 0, 0.0
        for seed in seeds:
            env, obs, _ = make_robotics_env(self.name, self.env_id, ood=ood, seed=seed)
            pol = cls()
            if hasattr(pol, "reset"):
                pol.reset({"nu": 30, "max_steps": 200})
            min_pb, min_bg, first_succ = 9.0, 9.0, None
            for step in range(200):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(pol.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (30,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected (30,), got {act.shape}")
                raw_obs, _, term, trunc, info = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                min_pb = min(min_pb, float(np.linalg.norm(obs[30:33])))
                min_bg = min(min_bg, float(np.linalg.norm(obs[36:39])))
                if info.get("success", False) and first_succ is None:
                    first_succ = step + 1
                if term or trunc:
                    break
            env.close()
            sc = (
                15.0 * math.exp(-5.0 * max(0.0, min_pb - 0.04))
                + 60.0 * max(0.0, 1.0 - max(0.0, min_bg - 0.05) / 0.35)
                + ((15.0 + 10.0 * (1.0 - first_succ / 200.0)) if first_succ else 0.0)
            )
            per_seed.append(float(np.clip(sc, 0.0, 100.0)))
            succs += int(first_succ is not None)
        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {"success_rate": round(succs / len(seeds) * 100.0, 1)},
        )


@register_task
class DactylTactileTask(_MuJoCoRoboticsTask):
    name = "dactyl_tactile"
    env_id = "HandManipulateBlockRotateZ_ContinuousTouchSensorsDense-v1"
    domain = "20-DoF OpenAI Dactyl + 92 Tactile Pads Cube Rotation vs 115K-Param Neural Policy"
    max_steps = 100
    act_dim = 20
    target_latency_ms = 0.40
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (20,) in [-1, 1]. `obs` (167,): `[qpos/qvel(61), 92_tactile_pads(61:153), obj_pos(153:156), obj_quat(156:160), goal_pos(160:163), goal_quat(163:167)]`."
    )
    kit = (
        "HeuristicKit [20-DoF Dactyl + 92 Tactile Sensors — 4-Pole Symmetry Gait + Tactile Slip Reflex]:\n"
        "1. Exploit cube Z4 symmetry `[cos(4*theta), sin(4*theta)]` for cyclic finger-gaiting until Z-error enters wrist range.\n"
        "2. Boost finger flexion when 92-channel tactile contact sum drops (`slip_boost`) and lock final angle via wrist `WRJ1` servo!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("mean_final_deg", 90) > 15:
            return ["Cube Z-rotation inaccurate: combine 4-pole Fourier finger gaiting for large angles with `WRJ1` vernier wrist lock & 92-channel tactile slip reflex."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        ood = split == "ood"
        seeds = OOD_SEEDS if ood else ID_SEEDS
        per_seed, fin_degs, succs, steps, elapsed = [], [], 0, 0, 0.0
        for seed in seeds:
            env, obs, _ = make_robotics_env(self.name, self.env_id, ood=ood, seed=seed)
            pol = cls()
            if hasattr(pol, "reset"):
                pol.reset({"nu": 20, "max_steps": 100})
            min_ang, final_ang, dropped, first_succ = math.pi, math.pi, False, None
            for step in range(100):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(pol.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (20,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected (20,), got {act.shape}")
                raw_obs, _, term, trunc, info = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                ang = quat_angle_diff(obs[156:160], obs[163:167])
                min_ang, final_ang = min(min_ang, ang), ang
                if float(obs[155]) < 0.08:
                    dropped = True
                if float(info.get("is_success", 0.0)) > 0.5 and first_succ is None:
                    first_succ = step + 1
                if term or trunc:
                    break
            env.close()
            sc = (
                45.0 * max(0.0, 1.0 - min_ang / 1.6)
                + 30.0 * max(0.0, 1.0 - final_ang / 1.6)
                + (25.0 if first_succ else 0.0)
                - (20.0 if dropped else 0.0)
            )
            per_seed.append(float(np.clip(sc, 0.0, 100.0)))
            fin_degs.append(math.degrees(final_ang))
            succs += int(first_succ is not None)
        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {"success_rate": round(succs / len(seeds) * 100.0, 1), "mean_final_deg": round(float(np.mean(fin_degs)), 2)},
        )


@register_task
class FrankaKitchenTask(_MuJoCoRoboticsTask):
    name = "franka_kitchen"
    env_id = "FrankaKitchen-v1"
    domain = "9-DoF 3D Franka Panda 3-Appliance Multi-Task Kitchen vs 84K-Param Neural Policy"
    max_steps = 300
    act_dim = 9
    target_latency_ms = 0.45
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (9,) in [-1, 1] (`[dq_arm(7)/2.0, finger_1, finger_2]`). `obs` is (59,): `[panda_qpos(9), panda_qvel(9), "
        "obj_qpos(21), obj_qvel(20)]` (`slide_cabinet = obs[28]`, `microwave = obs[31]`, `kettle_xy = obs[32:34]`). "
        "Complete ALL 3 appliances (`microwave`, `kettle`, `slide cabinet`) in one continuous rollout under 2.5x stiff OOD hinges!"
    )
    kit = (
        "HeuristicKit [9-DoF Franka Emika Panda — Analytical 7-DoF FK/Jacobian + 3-Appliance Contact Automaton]:\n"
        "1. Use exact 7-DoF Panda Forward Kinematics & Damped-Least-Squares Jacobian `panda_dls_ik(q7, target_xyz)` with null-space posture.\n"
        "2. Track the circular microwave handle arc `panda_microwave_handle(micro_q)` until `micro_q <= -0.74`, then lift & push "
        "`kettle` to `(-0.23, 0.75)`, then slide the overhead cabinet `obs[28] >= 0.37` with closed-loop re-grasp on slip!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("mean_appliances_completed", 0) < 2.5:
            return ["Fewer than 3 appliances completed: chain `microwave` circular hinge pull -> `kettle` grasp & burner slide -> `slide cabinet` via `panda_dls_ik` with re-grasp reflex on slip!"]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        ood = split == "ood"
        seeds = OOD_SEEDS if ood else ID_SEEDS
        per_seed, done_counts = [], []
        steps, elapsed = 0, 0.0
        for seed in seeds:
            env, obs, _ = make_robotics_env(self.name, self.env_id, ood=ood, seed=seed)
            pol = cls()
            if hasattr(pol, "reset"):
                pol.reset({"nu": 9, "max_steps": self.max_steps})
            best_m, best_k, best_s = 0.0, 0.0, 0.0
            done_set: set[str] = set()
            for step in range(self.max_steps):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(pol.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (9,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected (9,), got {act.shape}")
                raw_obs, _, term, trunc, info = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                for c in info.get("episode_task_completions", []):
                    done_set.add(c)
                best_m = max(best_m, min(1.0, max(0.0, -float(obs[31])) / 0.75))
                best_k = max(best_k, max(0.0, 1.0 - max(0.0, float(np.linalg.norm(obs[32:34] - np.array([-0.23, 0.75]))) - 0.08) / 0.35))
                best_s = max(best_s, min(1.0, max(0.0, float(obs[28])) / 0.37))
                if len(done_set) == 3 or term or trunc:
                    break
            env.close()
            sc = (55.0 / 3.0) * (best_m + best_k + best_s) + 15.0 * len(done_set)
            per_seed.append(float(np.clip(sc, 0.0, 100.0)))
            done_counts.append(len(done_set))
        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {"mean_appliances_completed": round(float(np.mean(done_counts)), 2), "full_3of3_rate": round(sum(c == 3 for c in done_counts) / len(seeds) * 100.0, 1)},
        )


@register_task
class AntMazeNavTask(_MuJoCoRoboticsTask):
    name = "ant_maze_nav"
    env_id = "AntMaze_UMazeDense-v5"
    domain = "8-DoF 3D Quadruped Walled-Labyrinth U-Maze vs 97K-Param Goal-Conditioned Policy"
    max_steps = 700
    act_dim = 8
    target_latency_ms = 0.35
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs: np.ndarray, step: int) -> np.ndarray` "
        "of shape (8,) in [-1, 1]. `obs` is (109,): `[ant_obs(105), xy_pos(105:107), desired_goal_xy(107:109)]`. "
        "Note `ant.xml` actuator order is `[Leg4(0:2), Leg1(2:4), Leg2(4:6), Leg3(6:8)]` while `obs[5:13]` starts at `Leg1`! "
        "OOD places goals across the 3D center brick wall (`x in [-6, 2], y in [-2, 2]`) with +25% payload & slippery floor."
    )
    kit = (
        "HeuristicKit [8-DoF 3D Quadruped Maze — Topological U-Corridor Waypoint Graph + Spot Posture Trot]:\n"
        "1. Direct Euclidean goal-seeking slams into the 3D center wall (`x <= 2, |y| <= 2`); route monotonically along the "
        "U-corridor centerline `(y=+4.1 -> x=+4.15 -> y=-4.1)` with inner-corner repulsion.\n"
        "2. Drive `quadruped_holonomic_trot(obs[:105], vx_w, vy_w, step)` using quaternion body-frame tilt leveling (`R_zz = 1 - 2*(qx^2 + qy^2)`)."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("success_rate", 0) < 85:
            return ["Quadruped stalled against 3D U-maze wall or flipped: route via U-corridor waypoints `(-4,4.1)->(4.15,4.1)->(4.15,-4.1)->(-4,-4.1)` and cap torque `0.78` with quaternion tilt leveling!"]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        ood = split == "ood"
        seeds = OOD_SEEDS if ood else ID_SEEDS
        per_seed, min_dists, succs = [], [], 0
        steps, elapsed = 0, 0.0
        for seed in seeds:
            env, obs, _ = make_robotics_env(self.name, self.env_id, ood=ood, seed=seed)
            goal = obs[107:109].copy()
            init_d = max(1.5, float(np.linalg.norm(obs[105:107] - goal)))
            pol = cls()
            if hasattr(pol, "reset"):
                pol.reset({"nu": 8, "max_steps": self.max_steps})
            min_d, first_succ = init_d, None
            for step in range(self.max_steps):
                t0 = time.perf_counter()
                try:
                    act = np.asarray(pol.act(obs.copy(), step), dtype=np.float64).reshape(-1)
                except Exception as exc:
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                if act.shape != (8,):
                    env.close()
                    return TaskEvalResult(self.name, split, error=f"Expected (8,), got {act.shape}")
                raw_obs, _, term, trunc, _ = env.step(np.clip(act, -1.0, 1.0))
                obs = flatten_obs(raw_obs)
                obs[107:109] = goal
                d = float(np.linalg.norm(obs[105:107] - goal))
                min_d = min(min_d, d)
                if d <= 0.65 and first_succ is None:
                    first_succ = step + 1
                    break
                if term or trunc:
                    break
            env.close()
            prog = 70.0 * max(0.0, 1.0 - max(0.0, min_d - 0.55) / init_d)
            bonus = (20.0 + 10.0 * (1.0 - first_succ / float(self.max_steps))) if first_succ else 0.0
            per_seed.append(float(np.clip(prog + bonus, 0.0, 100.0)))
            min_dists.append(min_d)
            succs += int(first_succ is not None)
        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {"success_rate": round(succs / len(seeds) * 100.0, 1), "mean_min_goal_dist_m": round(float(np.mean(min_dists)), 2)},
        )
