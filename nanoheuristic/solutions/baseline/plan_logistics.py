"""Baseline-Naive heuristic for Plan-GridLogistics: Manhattan greedy toward nearest active goal."""

from __future__ import annotations


class LogisticsPolicy:
    def reset(self, info: dict) -> None:
        pass

    def act(self, obs: dict, step: int) -> int:
        r, c = obs["pos"]
        walls = set(obs["local_walls"])
        # Pick target: nearest dropoff if carrying, else nearest waiting pickup
        targets = []
        if obs["battery"] <= 8:
            targets = list(obs["chargers"])
        elif obs["carrying"]:
            for p in obs["packages"]:
                if p["id"] in obs["carrying"]:
                    targets.append(p["dropoff"])
        else:
            for p in obs["packages"]:
                if p["status"] == "waiting":
                    targets.append(p["pickup"])
        if not targets:
            return 4

        tr, tc = min(targets, key=lambda t: abs(t[0] - r) + abs(t[1] - c))
        moves = [(0, -1, 0), (1, 1, 0), (2, 0, -1), (3, 0, 1)]
        best_act = 4
        best_d = 999
        sz = obs["grid_size"]
        for a, dr, dc in moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < sz and 0 <= nc < sz and (nr, nc) not in walls:
                d = abs(tr - nr) + abs(tc - nc)
                if d < best_d:
                    best_d = d
                    best_act = a
        return best_act
