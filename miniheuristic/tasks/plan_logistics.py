"""Task 4: Plan-GridLogistics — Battery-constrained multi-pickup/delivery routing under fog-of-war."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np

from miniheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0)}


def _bfs_reachable(grid: np.ndarray, start: tuple[int, int]) -> set[tuple[int, int]]:
    h, w = grid.shape
    seen, q = {start}, deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == 0 and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return seen


class GridLogisticsEnv:
    capacity = 2
    vis_radius = 4

    def __init__(self, seed: int, ood: bool = False):
        self.rng = np.random.default_rng(seed)
        self.size = 14 if not ood else 18
        self.n_packages = 5 if not ood else 7
        self.max_battery = 26 if not ood else 28
        self.max_steps = 110 if not ood else 160
        wall_prob = 0.16 if not ood else 0.22

        start = (self.size // 2, self.size // 2)
        for _ in range(30):
            grid = (self.rng.random((self.size, self.size)) < wall_prob).astype(np.int8)
            grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 0
            grid[start] = 0
            reach = sorted(_bfs_reachable(grid, start))
            if len(reach) >= int(self.size * self.size * 0.65):
                break
        self.grid, self.start = grid, start

        n_ch = 2 if not ood else 3
        idx = self.rng.choice(len(reach), size=n_ch + 2 * self.n_packages, replace=False)
        self.chargers = [start] + [reach[int(i)] for i in idx[1:n_ch]]
        self.packages_init = [
            {
                "id": pid,
                "pickup": reach[int(idx[n_ch + 2 * pid])],
                "dropoff": reach[int(idx[n_ch + 2 * pid + 1])],
                "deadline": int(self.rng.integers(int(self.max_steps * 0.45), self.max_steps + 1)),
                "status": "waiting",
            }
            for pid in range(self.n_packages)
        ]
        self.reset()

    def reset(self) -> dict[str, Any]:
        self.pos, self.battery, self.step_idx = self.start, self.max_battery, 0
        self.packages = [dict(p) for p in self.packages_init]
        self.carrying: list[int] = []
        self.delivered_on_time = self.delivered_late = self.wall_bumps = 0
        self.battery_dead = False
        return self._get_obs()

    def _get_obs(self) -> dict[str, Any]:
        r, c = self.pos
        R = self.vis_radius
        r0, r1 = max(0, r - R), min(self.size, r + R + 1)
        c0, c1 = max(0, c - R), min(self.size, c + R + 1)
        wr, wc = np.nonzero(self.grid[r0:r1, c0:c1])
        local_walls = [(int(r0 + dr), int(c0 + dc)) for dr, dc in zip(wr, wc)]
        return {
            "grid_size": self.size,
            "pos": self.pos,
            "battery": self.battery,
            "max_battery": self.max_battery,
            "capacity": self.capacity,
            "carrying": list(self.carrying),
            "chargers": list(self.chargers),
            "packages": [dict(p) for p in self.packages],
            "local_walls": local_walls,
            "vis_radius": R,
            "step": self.step_idx,
            "max_steps": self.max_steps,
        }

    def step(self, action: int) -> tuple[dict[str, Any], bool]:
        dr, dc = ACTIONS.get(action, (0, 0))
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        if 0 <= nr < self.size and 0 <= nc < self.size and self.grid[nr, nc] == 0:
            if (nr, nc) != self.pos:
                self.pos = (nr, nc)
                self.battery -= 1
        else:
            self.wall_bumps += 1
            self.battery -= 1
        self.step_idx += 1

        if self.pos in self.chargers:
            self.battery = self.max_battery

        for pid in list(self.carrying):
            pkg = self.packages[pid]
            if pkg["dropoff"] == self.pos:
                pkg["status"] = "delivered"
                self.carrying.remove(pid)
                if self.step_idx <= pkg["deadline"]:
                    self.delivered_on_time += 1
                else:
                    self.delivered_late += 1

        for pkg in self.packages:
            if pkg["status"] == "waiting" and pkg["pickup"] == self.pos and len(self.carrying) < self.capacity:
                pkg["status"] = "carrying"
                self.carrying.append(pkg["id"])

        if self.battery <= 0 and self.pos not in self.chargers:
            self.battery_dead = True
        all_done = all(p["status"] == "delivered" for p in self.packages)
        return self._get_obs(), self.battery_dead or all_done or (self.step_idx >= self.max_steps)

    def episode_score(self) -> float:
        base = ((self.delivered_on_time + 0.55 * self.delivered_late) / self.n_packages) * 90.0
        eff = (
            10.0 * max(0.0, 1.0 - self.step_idx / self.max_steps)
            if (self.delivered_on_time + self.delivered_late == self.n_packages)
            else 0.0
        )
        return float(np.clip((base * 0.65 if self.battery_dead else base) + eff, 0.0, 100.0))


@register_task
class PlanGridLogisticsTask(BaseTask):
    name = "plan_logistics"
    domain = "Long-Horizon Planning"
    policy_class = "LogisticsPolicy"
    target_latency_ms = 1.5
    interface_hint = (
        "Define `class LogisticsPolicy` with `reset(self, info)` and `act(self, obs, step) -> int` "
        "(0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=WAIT)."
    )
    kit = (
        "HeuristicKit [Long-Horizon Planning]:\n"
        "1. Keep persistent `self.known_walls` updated from `obs['local_walls']` and run BFS (`grid_bfs_distances`).\n"
        "2. Enforce battery safety invariant: `d_target + min_charger_dist(target) + safety_margin <= battery`.\n"
        "3. Prioritize deadline slack and batch up to capacity=2 packages."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        hints = []
        if diag.get("battery_death_rate", 0) > 5.0:
            hints.append("Battery deaths! Check `dist_to_target + dist_to_charger + margin <= battery` before moving.")
        if diag.get("mean_wall_bumps", 0) > 1.0:
            hints.append("Wall bumps! Persist discovered walls across steps and plan via BFS.")
        if diag.get("late_rate", 0) > 15.0 or diag.get("undelivered_rate", 0) > 15.0:
            hints.append("Missed/late packages: score candidates by deadline slack and batch capacity=2.")
        return hints

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err

        n_maps = 16 if split == "id" else 20
        base_seed = 400 if split == "id" else 4000
        ood = split == "ood"
        per_seed: list[float] = []
        steps, elapsed, deaths, on_time, late, pkgs, bumps = 0, 0.0, 0, 0, 0, 0, 0

        for m in range(n_maps):
            env = GridLogisticsEnv(seed=base_seed + m, ood=ood)
            obs = env.reset()
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"grid_size": env.size, "max_battery": env.max_battery})

            done = False
            while not done:
                t0 = time.perf_counter()
                try:
                    act = int(policy.act(obs, env.step_idx))
                except Exception as exc:
                    return TaskEvalResult(self.name, split, per_seed_scores=per_seed, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                obs, done = env.step(act)

            per_seed.append(env.episode_score())
            deaths += int(env.battery_dead)
            on_time += env.delivered_on_time
            late += env.delivered_late
            pkgs += env.n_packages
            bumps += env.wall_bumps

        return TaskEvalResult(
            self.name,
            split,
            float(np.mean(per_seed)),
            per_seed,
            (elapsed / max(steps, 1)) * 1000.0,
            {
                "on_time_rate": round(on_time / max(pkgs, 1) * 100.0, 1),
                "late_rate": round(late / max(pkgs, 1) * 100.0, 1),
                "undelivered_rate": round((pkgs - on_time - late) / max(pkgs, 1) * 100.0, 1),
                "battery_death_rate": round(deaths / n_maps * 100.0, 1),
                "mean_wall_bumps": round(bumps / n_maps, 2),
            },
        )
