"""LogisticsPolicy for Plan-GridLogistics using BFS shortest-path, battery safety, and deadline priority."""

from __future__ import annotations

from collections import deque


class LogisticsPolicy:
    def reset(self, info: dict) -> None:
        self.known_walls = set()

    def _bfs(self, start: tuple[int, int], goal: tuple[int, int], sz: int, walls: set) -> list[int]:
        # Returns sequence of actions (0:UP, 1:DOWN, 2:LEFT, 3:RIGHT)
        if start == goal:
            return []
        queue = deque([(start[0], start[1], [])])
        visited = {start}
        moves_map = {(-1, 0): 0, (1, 0): 1, (0, -1): 2, (0, 1): 3}

        while queue:
            r, c, path = queue.popleft()
            if (r, c) == goal:
                return path
            for dr, dc, a in [(-1, 0, 0), (1, 0, 1), (0, -1, 2), (0, 1, 3)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < sz and 0 <= nc < sz and (nr, nc) not in walls and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    queue.append((nr, nc, path + [a]))
        return []

    def act(self, obs: dict, step: int) -> int:
        r, c = obs["pos"]
        sz = obs["grid_size"]
        battery = obs["battery"]
        max_battery = obs["max_battery"]
        carrying = obs["carrying"]
        packages = obs["packages"]
        chargers = obs["chargers"]

        for w in obs["local_walls"]:
            self.known_walls.add(w)

        # Safety check: if battery low or distance to nearest charger + path to goal > battery, go to charger
        nearest_charger = min(chargers, key=lambda ch: abs(ch[0] - r) + abs(ch[1] - c))
        dist_to_charger = abs(nearest_charger[0] - r) + abs(nearest_charger[1] - c)

        if battery <= dist_to_charger + 3 and (r, c) != nearest_charger:
            path = self._bfs((r, c), nearest_charger, sz, self.known_walls)
            if path:
                return path[0]

        # Determine target
        target = None
        if carrying:
            # Head to dropoff of carried package
            for p in packages:
                if p["id"] in carrying:
                    target = p["dropoff"]
                    break
        else:
            # Head to pickup of highest priority (earliest deadline) waiting package
            waiting = [p for p in packages if p["status"] == "waiting"]
            if waiting:
                best_p = min(waiting, key=lambda p: p["deadline"])
                target = best_p["pickup"]

        if target is None and chargers:
            target = nearest_charger

        if target is None:
            return 4

        if (r, c) == target:
            return 4

        path = self._bfs((r, c), target, sz, self.known_walls)
        if path:
            return path[0]

        return 4
