"""Task 4: Plan-GridLogistics — Battery-constrained multi-pickup/delivery routing under fog-of-war.

Inspired by long-horizon planning & resource management:
- Gridworld with walls, charging stations, and K packages (each has pickup (r,c), dropoff (r,c),
  and deadline step).
- Agent has capacity=2, finite battery (drains 1/move, recharges to full on a charger tile),
  and partial visibility (sees walls within Chebyshev radius R=4; package coords & charger coords
  are known, discovered walls persist in agent's own memory if it tracks them!).
- Actions: 0=UP(-1,0), 1=DOWN(1,0), 2=LEFT(0,-1), 3=RIGHT(0,1), 4=WAIT/INTERACT.
  (Auto-pickup/dropoff/recharge also trigger on stepping onto the tile.)
- ID split: 16 maps of size 14x14, 5 packages, battery=26, max_steps=110.
- OOD split: 20 maps of size 18x18, 7 packages, tighter battery=28, higher wall density,
  max_steps=160. Tests whether the heuristic discovers scalable algorithmic planning
  (persistent fog-of-war map + A*/BFS + deadline-aware TSP/regret + battery-margin safety)
  rather than brittle greedy Manhattan rules.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np

from miniheuristic.tasks.base import BaseTask, TaskEvalResult

ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0)}


def _bfs_reachable(grid: np.ndarray, start: tuple[int, int]) -> set[tuple[int, int]]:
    h, w = grid.shape
    seen = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == 0 and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return seen


class GridLogisticsEnv:
    def __init__(self, seed: int, ood: bool = False):
        self.rng = np.random.default_rng(seed)
        self.ood = ood
        self.size = 14 if not ood else 18
        self.n_packages = 5 if not ood else 7
        self.max_battery = 26 if not ood else 28
        self.max_steps = 110 if not ood else 160
        self.capacity = 2
        self.vis_radius = 4
        wall_prob = 0.16 if not ood else 0.22

        # Generate connected map
        for _attempt in range(30):
            grid = (self.rng.random((self.size, self.size)) < wall_prob).astype(np.int8)
            grid[0, :] = 0
            grid[-1, :] = 0
            grid[:, 0] = 0
            grid[:, -1] = 0
            start = (self.size // 2, self.size // 2)
            grid[start] = 0
            reach = list(_bfs_reachable(grid, start))
            if len(reach) >= int(self.size * self.size * 0.65):
                break
        self.grid = grid
        self.start = start
        reach_arr = sorted(reach)

        # Place 2 chargers (ID) or 3 chargers (OOD) well-spread
        n_chargers = 2 if not ood else 3
        chosen_idx = self.rng.choice(len(reach_arr), size=n_chargers + 2 * self.n_packages, replace=False)
        self.chargers = [reach_arr[int(i)] for i in chosen_idx[:n_chargers]]
        # Ensure one charger is near start
        self.chargers[0] = start

        self.packages_init: list[dict[str, Any]] = []
        ptr = n_chargers
        for pid in range(self.n_packages):
            pu = reach_arr[int(chosen_idx[ptr])]
            do = reach_arr[int(chosen_idx[ptr + 1])]
            ptr += 2
            deadline = int(self.rng.integers(int(self.max_steps * 0.45), self.max_steps + 1))
            self.packages_init.append(
                {
                    "id": pid,
                    "pickup": pu,
                    "dropoff": do,
                    "deadline": deadline,
                    "status": "waiting",  # waiting | carrying | delivered
                }
            )

        self.reset()

    def reset(self) -> dict[str, Any]:
        self.pos = self.start
        self.battery = self.max_battery
        self.step_idx = 0
        self.packages = [dict(p) for p in self.packages_init]
        self.carrying: list[int] = []
        self.delivered_on_time = 0
        self.delivered_late = 0
        self.battery_dead = False
        self.wall_bumps = 0
        return self._get_obs()

    def _get_obs(self) -> dict[str, Any]:
        r, c = self.pos
        R = self.vis_radius
        local_walls = []
        for dr in range(-R, R + 1):
            for dc in range(-R, R + 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size and self.grid[nr, nc] == 1:
                    local_walls.append((nr, nc))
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
            "vis_radius": self.vis_radius,
            "step": self.step_idx,
            "max_steps": self.max_steps,
        }

    def step(self, action: int) -> tuple[dict[str, Any], bool]:
        if action not in ACTIONS:
            action = 4
        dr, dc = ACTIONS[action]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        if 0 <= nr < self.size and 0 <= nc < self.size and self.grid[nr, nc] == 0:
            if (nr, nc) != self.pos:
                self.pos = (nr, nc)
                self.battery -= 1
        else:
            self.wall_bumps += 1
            self.battery -= 1

        self.step_idx += 1

        # Recharge if on charger
        if self.pos in self.chargers:
            self.battery = self.max_battery

        # Drop off any carried packages whose destination is current pos
        for pid in list(self.carrying):
            pkg = self.packages[pid]
            if pkg["dropoff"] == self.pos:
                pkg["status"] = "delivered"
                self.carrying.remove(pid)
                if self.step_idx <= pkg["deadline"]:
                    self.delivered_on_time += 1
                else:
                    self.delivered_late += 1

        # Pick up waiting packages if capacity permits
        for pkg in self.packages:
            if (
                pkg["status"] == "waiting"
                and pkg["pickup"] == self.pos
                and len(self.carrying) < self.capacity
            ):
                pkg["status"] = "carrying"
                self.carrying.append(pkg["id"])

        if self.battery <= 0 and self.pos not in self.chargers:
            self.battery_dead = True

        all_done = all(p["status"] == "delivered" for p in self.packages)
        done = self.battery_dead or all_done or (self.step_idx >= self.max_steps)
        return self._get_obs(), done

    def episode_score(self) -> float:
        # On-time delivery = 1.0, late delivery = 0.55; small efficiency bonus if all delivered
        pts = self.delivered_on_time * 1.0 + self.delivered_late * 0.55
        base = (pts / self.n_packages) * 90.0
        eff_bonus = 0.0
        if self.delivered_on_time + self.delivered_late == self.n_packages:
            eff_bonus = 10.0 * max(0.0, 1.0 - self.step_idx / self.max_steps)
        if self.battery_dead:
            base *= 0.65
        return float(np.clip(base + eff_bonus, 0.0, 100.0))


class PlanGridLogisticsTask(BaseTask):
    name = "plan_logistics"
    domain = "Long-Horizon Planning"
    target_latency_ms = 1.5
    interface_hint = (
        "Define `class LogisticsPolicy` with `reset(self, info: dict)` and `act(self, obs: dict, step: int) -> int`. "
        "Actions: 0=UP(-1,0), 1=DOWN(1,0), 2=LEFT(0,-1), 3=RIGHT(0,1), 4=WAIT. "
        "obs has keys: grid_size, pos, battery, max_battery, capacity, carrying, chargers, packages "
        "(list of {id, pickup, dropoff, deadline, status}), local_walls (walls within vis_radius=4), step, max_steps. "
        "Optional module-level `PARAMS = {...}` dict."
    )

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls = getattr(module, "LogisticsPolicy", None)
        if policy_cls is None:
            return TaskEvalResult(self.name, split, 0.0, [], 0.0, error="Missing class `LogisticsPolicy`")

        n_maps = 16 if split == "id" else 20
        base_seed = 400 if split == "id" else 4000
        ood = split == "ood"

        per_seed: list[float] = []
        total_steps = 0
        total_time = 0.0
        battery_deaths = 0
        on_time_total = 0
        late_total = 0
        pkg_total = 0
        wall_bumps_total = 0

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
                    return TaskEvalResult(
                        self.name, split, 0.0, per_seed, 0.0, error=f"Runtime error: {exc}"
                    )
                total_time += time.perf_counter() - t0
                total_steps += 1
                obs, done = env.step(act)

            per_seed.append(env.episode_score())
            if env.battery_dead:
                battery_deaths += 1
            on_time_total += env.delivered_on_time
            late_total += env.delivered_late
            pkg_total += env.n_packages
            wall_bumps_total += env.wall_bumps

        mean_score = float(np.mean(per_seed))
        latency_ms = (total_time / max(total_steps, 1)) * 1000.0
        diagnostics = {
            "on_time_rate": round(on_time_total / max(pkg_total, 1) * 100.0, 1),
            "late_rate": round(late_total / max(pkg_total, 1) * 100.0, 1),
            "undelivered_rate": round(
                (pkg_total - on_time_total - late_total) / max(pkg_total, 1) * 100.0, 1
            ),
            "battery_death_rate": round(battery_deaths / n_maps * 100.0, 1),
            "mean_wall_bumps": round(wall_bumps_total / n_maps, 2),
        }
        return TaskEvalResult(self.name, split, mean_score, per_seed, latency_ms, diagnostics)
