"""Small-Model Harness v2 (Verified Primitives + AutoTuner) for Plan-GridLogistics."""

from __future__ import annotations

from miniheuristic.opt.primitives import grid_bfs_distances

PARAMS = {
    "safety_margin": 1,
    "dropoff_bonus": 12.0,
    "urgency_weight": 0.6075
}


class LogisticsPolicy:
    def reset(self, info: dict) -> None:
        self.known_walls: set[tuple[int, int]] = set()

    def act(self, obs: dict, step: int) -> int:
        sz = obs["grid_size"]
        pos = obs["pos"]
        bat = obs["battery"]
        chargers = obs["chargers"]
        for w in obs["local_walls"]:
            self.known_walls.add(w)

        dist, first_act = grid_bfs_distances(sz, self.known_walls, pos)

        # Precompute min distance from any reachable tile to nearest charger
        ch_dists = [grid_bfs_distances(sz, self.known_walls, ch)[0] for ch in chargers]

        def min_ch(pt: tuple[int, int]) -> int:
            return min((cd.get(pt, 999) for cd in ch_dists), default=999)

        # Candidate targets: carried dropoffs + waiting pickups (if capacity allows)
        cands: list[tuple[float, tuple[int, int]]] = []
        carrying = set(obs["carrying"])
        n_rem = sum(1 for p in obs["packages"] if p["status"] != "delivered")

        for p in obs["packages"]:
            if p["id"] in carrying:
                tgt = p["dropoff"]
                d = dist.get(tgt, 999)
                if d >= 999:
                    continue
                is_last = (n_rem == 1)
                need = d if is_last else (d + min_ch(tgt) + int(PARAMS["safety_margin"]))
                if need <= bat:
                    slack = max(0, p["deadline"] - (step + d))
                    score = float(PARAMS["dropoff_bonus"]) - d - float(PARAMS["urgency_weight"]) * slack
                    cands.append((score, tgt))
            elif p["status"] == "waiting" and len(carrying) < obs["capacity"]:
                tgt = p["pickup"]
                d = dist.get(tgt, 999)
                if d >= 999:
                    continue
                need = d + min_ch(tgt) + int(PARAMS["safety_margin"])
                if need <= bat:
                    slack = max(0, p["deadline"] - (step + d))
                    score = -d - float(PARAMS["urgency_weight"]) * slack
                    cands.append((score, tgt))

        if cands:
            cands.sort(key=lambda x: -x[0])
            return first_act.get(cands[0][1], 4)

        # Otherwise route to nearest reachable charger
        best_ch = min(chargers, key=lambda ch: dist.get(ch, 999))
        return first_act.get(best_ch, 4)
