"""Safe Battery-Aware Logistics Policy with BFS and Dynamic Detours."""

from __future__ import annotations

PARAMS = {
    "battery_safety_margin": 5.525,
    "urgency_weight": 2.0,
    "dropoff_bonus": 5.0
}

class LogisticsPolicy:
    def reset(self, info: dict) -> None:
        self.known_walls: set[tuple[int, int]] = set()

    def _bfs_path(self, start: tuple[int, int], goal: tuple[int, int], walls: set[tuple[int, int]], grid_size: int) -> list[tuple[int, int]]:
        if start == goal:
            return [start]
        queue = [(start[0], start[1])]
        came_from = {start: None}
        while queue:
            curr = queue.pop(0)
            if curr == goal:
                path = []
                while curr is not None:
                    path.append(curr)
                    curr = came_from[curr]
                return path[::-1]
            r, c = curr
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size and (nr, nc) not in walls and (nr, nc) not in came_from:
                    came_from[(nr, nc)] = curr
                    queue.append((nr, nc))
        return []

    def act(self, obs: dict, step: int) -> int:
        r, c = obs["pos"]
        for w in obs["local_walls"]:
            self.known_walls.add(tuple(w))

        battery = obs["battery"]
        chargers = [tuple(ch) for ch in obs["chargers"]]
        grid_size = obs["grid_size"]
        carrying = set(obs["carrying"])

        # Nearest charger distance
        def min_charger_dist(pos: tuple[int, int]) -> int:
            if not chargers:
                return 0
            return min(abs(pos[0] - ch[0]) + abs(pos[1] - ch[1]) for ch in chargers)

        # Check battery safety
        if chargers:
            nearest_ch = min(chargers, key=lambda ch: abs(r - ch[0]) + abs(c - ch[1]))
            dist_to_ch = len(self._bfs_path((r, c), nearest_ch, self.known_walls, grid_size)) - 1
            if dist_to_ch < 0 or battery <= dist_to_ch + PARAMS["battery_safety_margin"]:
                # Head to charger
                target = nearest_ch
            else:
                target = None
        else:
            target = None

        if target is None:
            if carrying:
                # Target dropoff of carried package
                for p in obs["packages"]:
                    if p["id"] in carrying:
                        target = tuple(p["dropoff"])
                        break
            else:
                # Target best waiting package (slack = deadline - step - dist)
                waiting = [p for p in obs["packages"] if p["status"] == "waiting"]
                if waiting:
                    best_p = min(waiting, key=lambda p: p["deadline"] - step - (abs(r - p["pickup"][0]) + abs(c - p["pickup"][1])))
                    target = tuple(best_p["pickup"])

        if target is None and chargers:
            target = chargers[0]

        if target is None:
            return 4  # WAIT

        path = self._bfs_path((r, c), target, self.known_walls, grid_size)
        if len(path) < 2:
            return 4

        next_r, next_nc = path[1]
        dr, dc = next_r - r, next_nc - c
        # moves = [(0, -1, 0), (1, 1, 0), (2, 0, -1), (3, 0, 1)]
        # UP=(-1,0), DOWN=(1,0), LEFT=(0,-1), RIGHT=(0,1)
        if dr == -1 and dc == 0:
            return 0
        elif dr == 1 and dc == 0:
            return 1
        elif dr == 0 and dc == -1:
            return 2
        elif dr == 0 and dc == 1:
            return 3
        return 4
