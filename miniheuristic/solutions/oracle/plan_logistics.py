from collections import deque

PARAMS = {"safety_margin": 2, "ontime_w": 18.0, "late_w": 9.9, "step_w": 0.05, "bat_w": 0.03, "beam_w": 36, "max_depth": 10}
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class LogisticsPolicy:
    def __init__(self): self.reset({})

    def reset(self, info: dict):
        self.walls, self.seen, self.prev_pos, self.prev_act, self.prev_bat = set(), set(), None, 4, None
        self.chg_rate, self.instant_chg, self.plan_tgt, self.plan_need, self.plan_sig, self.plan_fin = 6.0, False, None, 0, None, False

    def _update_map(self, obs: dict, pos: tuple, bat: int, max_bat: int, chargers: list) -> bool:
        vr, n, old_w = int(obs.get("vis_radius", 2)), int(obs["grid_size"]), len(self.walls)
        self.seen.update((pos[0] + dr, pos[1] + dc) for dr in range(-vr, vr + 1) for dc in range(-vr, vr + 1) if 0 <= pos[0] + dr < n and 0 <= pos[1] + dc < n)
        lw = obs.get("local_walls", [])
        if lw is not None and len(lw) > 0:
            if isinstance(lw[0], (list, tuple)) and len(lw[0]) == 2 and isinstance(lw[0][0], (int, float)): self.walls.update((int(c[0]), int(c[1])) for c in lw)
            else: self.walls.update((pos[0] + dr - vr, pos[1] + dc - vr) for dr, row in enumerate(lw) for dc, val in enumerate(row) if val)
        if self.prev_pos == pos and self.prev_act in (0, 1, 2, 3): self.walls.add((pos[0] + DIRS[self.prev_act][0], pos[1] + DIRS[self.prev_act][1]))
        if pos in chargers and self.prev_bat is not None and bat > self.prev_bat:
            self.instant_chg, self.chg_rate = self.instant_chg or (self.prev_pos != pos and bat >= max_bat), float(max(1, bat - self.prev_bat))
        return len(self.walls) > old_w

    def _bfs(self, n: int, starts: list, chg_set=None):
        dist, q = [[999] * n for _ in range(n)], deque()
        fact, hit = ([[-1] * n for _ in range(n)], [[0] * n for _ in range(n)]) if chg_set is not None else (None, None)
        for r, c in starts:
            if 0 <= r < n and 0 <= c < n and (r, c) not in self.walls: dist[r][c] = 0; q.append((r, c))
        while q:
            r, c = q.popleft()
            d = dist[r][c] + 1
            for a, (dr, dc) in enumerate(DIRS):
                nr, nc = r + dr, c + dc
                if 0 <= nr < n and 0 <= nc < n and (nr, nc) not in self.walls:
                    if dist[nr][nc] > d:
                        dist[nr][nc] = d
                        if fact is not None: fact[nr][nc], hit[nr][nc] = (a if fact[r][c] == -1 else fact[r][c]), (hit[r][c] or ((nr, nc) in chg_set))
                        q.append((nr, nc))
                    elif fact is not None and dist[nr][nc] == d and not hit[nr][nc] and (hit[r][c] or (nr, nc) in chg_set):
                        fact[nr][nc], hit[nr][nc] = (a if fact[r][c] == -1 else fact[r][c]), 1
        return (dist, fact) if fact is not None else dist

    def _plan(self, n, pos, step, max_steps, bat, max_bat, cap, chargers, d_me, d_chg, pkgs, cm0, wm0):
        p, margin, cache = PARAMS, int(PARAMS["safety_margin"]), {pos: d_me}
        gd = lambda u, v: (cache.setdefault(u, self._bfs(n, [u])) if u not in cache else cache[u])[v[0]][v[1]]

        def moves(cur, tgt, t, b_cur, is_last):
            out, d, dc = [], gd(cur, tgt), d_chg[tgt[0]][tgt[1]]
            if d >= 999: return out
            em = 0 if tgt in self.seen else margin
            if d + (min(em, max(0, max_bat - d)) if is_last else 0) <= b_cur:
                out.append((tgt, t + d, b_cur - d, min(max_bat, d + (0 if is_last else dc + min(em, max(0, max_bat - (d + dc))))), False))
            if chargers and (d + dc + em > b_cur or b_cur < int(0.80 * max_bat)):
                nc = len(chargers)
                cc, cf, vis, best = [999] * nc, [None] * nc, [False] * nc, None
                for ci, ch in enumerate(chargers):
                    if gd(cur, ch) <= b_cur and gd(cur, ch) < 999: cc[ci], cf[ci] = gd(cur, ch), ch
                for _ in range(nc):
                    ci = min((i for i in range(nc) if not vis[i] and cc[i] < 999), key=lambda i: cc[i], default=-1)
                    if ci < 0: break
                    vis[ci], ch, d1 = True, chargers[ci], cc[ci]
                    b_arr, d2 = (max(0, b_cur - d1) if ch == cf[ci] else 0), gd(ch, tgt)
                    cs = 0 if self.instant_chg else max(0, int((max_bat - b_arr + self.chg_rate - 1) // self.chg_rate))
                    b_aft = max_bat if self.instant_chg else min(max_bat, b_arr + int(cs * self.chg_rate))
                    if d2 <= b_aft and (best is None or d1 + cs + d2 < best[0]):
                        best = (d1 + cs + d2, cf[ci], t + d1 + cs + d2, b_aft - d2, max_bat, True)
                    cs_h = max(0 if self.instant_chg else 1, cs)
                    for cj, ch2 in enumerate(chargers):
                        if not vis[cj] and gd(ch, ch2) <= max_bat and d1 + cs_h + gd(ch, ch2) < cc[cj]: cc[cj], cf[cj] = d1 + cs_h + gd(ch, ch2), cf[ci]
                if best is not None: out.append(best[1:])
            return out

        m_pkg, beam, best_done = len(pkgs), [(pos, step, bat, cm0, wm0, 0.0, None, 0, False)], (-1e9, None, 0, False)

        def consider(cur, t, b_cur, cm, wm, sc, ftgt, fneed, uchg):
            nonlocal best_done
            done_all = cm == 0 and wm == 0
            if ((b_cur >= 0) if done_all else (b_cur >= d_chg[cur[0]][cur[1]])) and sc - p["step_w"] * (t - step) > best_done[0]:
                best_done = (sc - p["step_w"] * (t - step), ftgt, fneed, done_all and not uchg)

        for _ in range(min(int(p["max_depth"]), 2 * m_pkg)):
            nxt = {}
            for cur, t, b_cur, cm, wm, sc, ftgt, fneed, uchg in beam:
                if (cm == 0 and wm == 0) or t >= max_steps: consider(cur, t, b_cur, cm, wm, sc, ftgt, fneed, uchg); continue
                acts = [(i, False, pkgs[i][1]) for i in range(m_pkg) if cm & (1 << i)] + ([(i, True, pkgs[i][0]) for i in range(m_pkg) if wm & (1 << i)] if cm.bit_count() < cap else [])
                prog = False
                for i, is_p, tg in acts:
                    ncm, nwm = (cm | (1 << i), wm ^ (1 << i)) if is_p else (cm ^ (1 << i), wm)
                    is_last = ncm == 0 and nwm == 0
                    for go_tg, nt, nb, nneed, did_c in moves(cur, tg, t, b_cur, is_last):
                        if nt > max_steps or nb < 0 or (not is_last and nb < d_chg[tg[0]][tg[1]] and max((gd(tg, pkgs[j][1]) if (ncm & (1 << j)) else gd(tg, pkgs[j][0]) + gd(pkgs[j][0], pkgs[j][1]) for j in range(m_pkg) if (ncm | nwm) & (1 << j)), default=0) > nb):
                            continue
                        prog, nsc = True, (sc if is_p else sc + (p["ontime_w"] if nt <= pkgs[i][2] else p["late_w"]))
                        nft, nfn, nuchg = ((go_tg, nneed) if ftgt is None else (ftgt, fneed)) + (uchg or did_c,)
                        ub = nsc - p["step_w"] * (nt - step) + p["bat_w"] * nb + sum((p["ontime_w"] if nt + dt <= pkgs[j][2] else p["late_w"]) for j in range(m_pkg) if (ncm | nwm) & (1 << j) for dt in (gd(tg, pkgs[j][1]) if (ncm & (1 << j)) else gd(tg, pkgs[j][0]) + gd(pkgs[j][0], pkgs[j][1]),) if nt + dt <= max_steps)
                        key = (tg, ncm, nwm, nb // 8)
                        if key not in nxt or (ub, -nt, nb) > (nxt[key][0], -nxt[key][2], nxt[key][3]): nxt[key] = (ub, tg, nt, nb, ncm, nwm, nsc, nft, nfn, nuchg)
                if not prog: consider(cur, t, b_cur, cm, wm, sc, ftgt, fneed, uchg)
            if not nxt: break
            beam = [z[1:] for z in sorted(nxt.values(), key=lambda z: (z[0], -z[2], z[3]), reverse=True)[: int(p["beam_w"])]]
        for st in beam: consider(*st)
        return best_done[1], best_done[2], best_done[3]

    def act(self, obs: dict, step: int) -> int:
        n, max_steps, pos, bat, max_bat, cap = int(obs["grid_size"]), int(obs.get("max_steps", 200)), (int(obs["pos"][0]), int(obs["pos"][1])), int(obs["battery"]), int(obs["max_battery"]), int(obs["capacity"])
        chargers = [(int(c[0]), int(c[1])) for c in obs.get("chargers", [])]
        new_wall, self.prev_pos, self.prev_bat = self._update_map(obs, pos, bat, max_bat, chargers), pos, bat
        d_me, a_me = self._bfs(n, [pos], set(chargers) if bat < max_bat else set())
        d_chg = self._bfs(n, chargers) if chargers else [[0] * n for _ in range(n)]
        carry_ids = {c["id"] if isinstance(c, dict) else c for c in obs.get("carrying", [])}
        pkgs, cm0, wm0, sig = [], 0, 0, []
        for pk in obs.get("packages", []):
            st = str(pk.get("status", "")).lower()
            is_c = pk["id"] in carry_ids or st == "carrying"
            if is_c or st in ("waiting", "pending", "available", "ready", "unpicked", "open"):
                pkgs.append(((int(pk["pickup"][0]), int(pk["pickup"][1])), (int(pk["dropoff"][0]), int(pk["dropoff"][1])), int(pk["deadline"])))
                sig.append((pk["id"], is_c)); cm0, wm0 = (cm0 | (1 << (len(pkgs) - 1)), wm0) if is_c else (cm0, wm0 | (1 << (len(pkgs) - 1)))
        if new_wall or tuple(sig) != self.plan_sig or self.plan_tgt is None or pos == self.plan_tgt or pos in chargers or d_me[self.plan_tgt[0]][self.plan_tgt[1]] >= 999:
            self.plan_tgt, self.plan_need, self.plan_fin = self._plan(n, pos, step, max_steps, bat, max_bat, cap, chargers, d_me, d_chg, pkgs, cm0, wm0); self.plan_sig = tuple(sig)
        best_tgt, best_need = self.plan_tgt, self.plan_need
        if pos in chargers and bat < max_bat and (best_tgt is None or best_tgt == pos or bat < min(max_bat, best_need)): self.prev_act = 4; return 4
        if best_tgt is None:
            chs = [ch for ch in chargers if 0 < d_me[ch[0]][ch[1]] < 999]; best_tgt = min(chs, key=lambda c: d_me[c[0]][c[1]]) if chs else pos
        a = a_me[best_tgt[0]][best_tgt[1]] if best_tgt != pos else 4
        if 0 <= a < 4 and chargers and best_tgt not in chargers and not self.plan_fin:
            nr, nc = pos[0] + DIRS[a][0], pos[1] + DIRS[a][1]
            if 1 + d_chg[nr][nc] + (0 if (nr, nc) in self.seen else 1) > bat:
                chs = [ch for ch in chargers if d_me[ch[0]][ch[1]] < 999]
                if chs: a, self.plan_tgt = a_me[min(chs, key=lambda c: d_me[c[0]][c[1]])[0]][min(chs, key=lambda c: d_me[c[0]][c[1]])[1]], None
        self.prev_act = a if a >= 0 else 4; return self.prev_act
