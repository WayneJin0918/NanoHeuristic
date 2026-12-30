"""Physics Control & Strategic Games Track (`track = "ctrl_game"`, 3 Tasks).

1. `control_pendulum` — Nonlinear Cart-Pole swing-up & moving target under OOD wind gusts
2. `game_hexgrid`     — 7x7 Hex topological board game vs. 2-ply tactical OOD opponent
3. `game_2048`        — Stochastic 4x4 2048 tile-merging game under adversarial 4-tile OOD spawns
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any

import numpy as np

from nanoheuristic.tasks._base import BaseTask, TaskEvalResult, register_task

# ---------------------------------------------------------------------------
# 1. control_pendulum (Underactuated Cart-Pole Swing-Up & Tracking)
# ---------------------------------------------------------------------------


class PendulumCartEnv:
    dt = 0.02
    max_steps = 300
    x_limit = 2.4
    g = 9.81

    def __init__(self, seed: int, ood: bool = False):
        self.rng = r = np.random.default_rng(seed)
        if not ood:
            self.m_c, self.m_p, self.L, self.force_mag = 1.0, 0.15, 0.5, 14.0
            self.friction_c, self.friction_p, self.obs_noise, self.wind_amp = 0.05, 0.005, 0.008, 0.0
            self.target_freq, self.target_amp = 0.55, 0.75
        else:
            self.m_c, self.m_p = float(r.uniform(0.95, 1.15)), float(r.uniform(0.17, 0.21))
            self.L, self.force_mag = float(r.uniform(0.55, 0.65)), float(r.uniform(13.0, 15.0))
            self.friction_c, self.friction_p = float(r.uniform(0.04, 0.10)), float(r.uniform(0.004, 0.012))
            self.obs_noise, self.wind_amp = 0.018, float(r.uniform(0.8, 1.6))
            self.target_freq, self.target_amp = float(r.uniform(0.7, 1.05)), float(r.uniform(0.85, 1.15))
        self.phase, self.wind_phase = float(r.uniform(0.0, 2.0 * math.pi)), float(r.uniform(0.0, 2.0 * math.pi))
        self.state = np.zeros(4, dtype=np.float64)
        self.step_idx = 0

    def reset(self) -> np.ndarray:
        self.step_idx = 0
        r = self.rng
        self.state = np.array([
            float(r.uniform(-0.35, 0.35)), float(r.uniform(-0.2, 0.2)),
            math.pi + float(r.uniform(-0.35, 0.35)), float(r.uniform(-0.3, 0.3)),
        ], dtype=np.float64)
        return self._get_obs()

    def _target(self, t: float) -> tuple[float, float]:
        ang = self.target_freq * t + self.phase
        return self.target_amp * math.sin(ang), self.target_amp * self.target_freq * math.cos(ang)

    def _get_obs(self) -> np.ndarray:
        x, xd, th, thd = self.state
        tx, tv = self._target(self.step_idx * self.dt)
        obs = np.array([x, xd, math.cos(th), math.sin(th), thd, tx, tv], dtype=np.float64)
        if self.obs_noise > 0:
            obs[:5] += self.rng.normal(0.0, self.obs_noise, size=5)
        return obs

    def _deriv(self, s: np.ndarray, force: float, wind: float) -> np.ndarray:
        _, xd, th, thd = s
        st, ct = math.sin(th), math.cos(th)
        tot_m, ml = self.m_c + self.m_p, self.m_p * self.L
        temp = (force - self.friction_c * xd + wind + ml * thd * thd * st) / tot_m
        th_acc = (self.g * st - ct * temp - self.friction_p * thd / ml) / (self.L * (4.0 / 3.0 - (self.m_p * ct * ct) / tot_m))
        return np.array([xd, temp - (ml * th_acc * ct) / tot_m, thd, th_acc], dtype=np.float64)

    def step(self, action: float) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        u = float(np.clip(action, -1.0, 1.0))
        u = u if math.isfinite(u) else 0.0
        force, t = u * self.force_mag, self.step_idx * self.dt
        wind = self.wind_amp * math.sin(1.7 * t + self.wind_phase) if self.wind_amp > 0 else 0.0
        s, dt = self.state, self.dt
        k1 = self._deriv(s, force, wind)
        k2 = self._deriv(s + 0.5 * dt * k1, force, wind)
        k3 = self._deriv(s + 0.5 * dt * k2, force, wind)
        k4 = self._deriv(s + dt * k3, force, wind)
        self.state = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.step_idx += 1
        x, _, th, _ = self.state
        tx, _ = self._target(self.step_idx * dt)
        cos_th, pos_err = math.cos(th), abs(x - tx)
        track = math.exp(-1.2 * pos_err * pos_err) if cos_th > 0.7 else 0.0
        reward = 0.65 * (0.5 * (cos_th + 1.0)) + 0.35 * track - 0.02 * (u * u)
        oob = abs(x) > self.x_limit
        if oob:
            reward -= 1.0
        return self._get_obs(), reward, oob or (self.step_idx >= self.max_steps), {"upright": cos_th > 0.85, "pos_err": pos_err, "out_of_bounds": oob}


@register_task
class ControlPendulumTask(BaseTask):
    name = "control_pendulum"
    track = "ctrl_game"
    domain = "Nonlinear Cart-Pole Swing-Up Control"
    policy_class = "Policy"
    target_latency_ms = 0.25
    interface_hint = (
        "Define `class Policy` with `reset(self, info)` and `act(self, obs, step) -> float` in [-1, 1]. "
        "obs = [x, x_dot, cos(th), sin(th), th_dot, target_x, target_vx], th=0 upright."
    )
    kit = (
        "HeuristicKit [Continuous Control]:\n"
        "1. Energy swing-up: E = 0.5*thd^2/omega_sq + (cos_th - 1); u ~ k_e*E*sign(thd*cos_th) - k_xc*x - k_vc*xd.\n"
        "2. Smooth handoff to upright LQR/PD + integral wind disturbance observer."
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("mean_upright_frac", 0) < 0.65:
            return ["Slow/failed swing-up: use Astrom-Furuta energy shaping before blending into upright LQR."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        seeds = list(range(100, 116)) if split == "id" else list(range(1000, 1024))
        ood = split == "ood"
        per_seed, up_fracs, steps, elapsed = [], [], 0, 0.0
        for seed in seeds:
            env = PendulumCartEnv(seed=seed, ood=ood)
            obs = env.reset()
            policy = policy_cls()
            if hasattr(policy, "reset"):
                policy.reset({"dt": env.dt, "x_limit": env.x_limit, "max_steps": env.max_steps})
            ep_ret, up_steps = 0.0, 0
            for step in range(env.max_steps):
                t0 = time.perf_counter()
                try:
                    act = policy.act(obs.copy(), step)
                except Exception as exc:
                    return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                steps += 1
                obs, rew, done, info = env.step(act)
                ep_ret += rew
                up_steps += int(info["upright"])
                if info["out_of_bounds"] or done:
                    break
            per_seed.append(float(np.clip(ep_ret / 260.0 * 100.0, 0.0, 100.0)))
            up_fracs.append(up_steps / env.max_steps)
        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(steps, 1)) * 1000.0,
            {"mean_upright_frac": round(float(np.mean(up_fracs)), 3), "worst_3_scores": [round(x, 2) for x in sorted(per_seed)[:3]]},
        )


# ---------------------------------------------------------------------------
# 2. game_hexgrid (7x7 Hex Adversarial Board Game)
# ---------------------------------------------------------------------------

BOARD_SIZE = 7
HEX_DIRS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))


def _connects_tb(b: np.ndarray) -> bool:
    n = b.shape[0]
    stack = [(0, c) for c in range(n) if b[0, c] == 1]
    seen = set(stack)
    while stack:
        r, c = stack.pop()
        if r == n - 1:
            return True
        for dr, dc in HEX_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and b[nr, nc] == 1 and (nr, nc) not in seen:
                seen.add((nr, nc))
                stack.append((nr, nc))
    return False


def _hex_winner(board: np.ndarray) -> int:
    return 1 if _connects_tb(board) else (-1 if _connects_tb(-board.T) else 0)


def _hex_spd(board: np.ndarray, player: int) -> float:
    b = board if player == 1 else -board.T
    n = b.shape[0]
    dist = np.full((n, n), 999, dtype=np.int32)
    dq: deque[tuple[int, int]] = deque()
    for c in range(n):
        if b[0, c] != -1:
            cost = 0 if b[0, c] == 1 else 1
            dist[0, c] = cost
            dq.appendleft((0, c)) if cost == 0 else dq.append((0, c))
    while dq:
        r, c = dq.popleft()
        d = int(dist[r, c])
        if r == n - 1:
            return float(d)
        for dr, dc in HEX_DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and b[nr, nc] != -1:
                step = 0 if b[nr, nc] == 1 else 1
                if d + step < dist[nr, nc]:
                    dist[nr, nc] = d + step
                    dq.appendleft((nr, nc)) if step == 0 else dq.append((nr, nc))
    return 999.0


class _HexOpp:
    def __init__(self, strength: str, seed: int):
        self.strength = strength
        self.rng = np.random.default_rng(seed)

    def select_move(self, board: np.ndarray, player: int) -> tuple[int, int]:
        n = board.shape[0]
        empties = list(zip(*np.where(board == 0)))
        if len(empties) == 1:
            return int(empties[0][0]), int(empties[0][1])
        if self.strength == "greedy":
            best_sc, best_mv = -1e9, (int(empties[0][0]), int(empties[0][1]))
            for r, c in empties:
                board[r, c] = player
                sc = _hex_spd(board, -player) - _hex_spd(board, player) - 0.06 * (abs(r - 3) + abs(c - 3)) + float(self.rng.normal(0.0, 0.18))
                board[r, c] = 0
                if sc > best_sc:
                    best_sc, best_mv = sc, (int(r), int(c))
            return best_mv
        scored = []
        for r, c in empties:
            board[r, c] = player
            md = _hex_spd(board, player)
            if md == 0.0:
                board[r, c] = 0
                return int(r), int(c)
            od = _hex_spd(board, -player)
            board[r, c] = 0
            scored.append(((od - md) - 0.08 * (abs(r - 3) + abs(c - 3)), int(r), int(c)))
        scored.sort(key=lambda x: -x[0])
        best_val, best_mv = -1e9, (scored[0][1], scored[0][2])
        for _, r, c in scored[:8]:
            board[r, c] = player
            rem = list(zip(*np.where(board == 0)))
            replies = sorted(((sum(1 for dr, dc in HEX_DIRS if 0 <= rr + dr < n and 0 <= cc + dc < n and board[rr + dr, cc + dc] != 0), int(rr), int(cc)) for rr, cc in rem), key=lambda x: -x[0])[:12]
            worst = 1e9
            for _, rr, cc in replies:
                board[rr, cc] = -player
                worst = min(worst, _hex_spd(board, -player) - _hex_spd(board, player))
                board[rr, cc] = 0
            board[r, c] = 0
            tot = worst + float(self.rng.normal(0.0, 0.05))
            if tot > best_val:
                best_val, best_mv = tot, (r, c)
        return best_mv


@register_task
class GameHexGridTask(BaseTask):
    name = "game_hexgrid"
    track = "ctrl_game"
    domain = "7x7 Hex Topological Board Game"
    policy_class = "HexPolicy"
    target_latency_ms = 5.0
    interface_hint = (
        "Define `class HexPolicy` with `select_move(self, board, player, step) -> tuple[int, int]`. "
        "7x7 int8 board (0=empty, 1=Top-Bottom, -1=Left-Right)."
    )
    kit = "HeuristicKit [7x7 Hex]: Canonicalize `-board.T` for player -1; combine bridge-aware electrical resistance + 2-ply minimax."

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("win_rate_as_P2_LR", 0) < diag.get("win_rate_as_P1_TB", 0) - 15:
            return ["Asymmetric P1 vs P2 win rate: canonicalize `-board.T` for Player -1."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        policy_cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        n_games = 16 if split == "id" else 20
        strength = "greedy" if split == "id" else "tactical_strong"
        base_seed = 300 if split == "id" else 3000
        per_game, wins, games, total_moves, total_time = [], {1: 0, -1: 0}, {1: 0, -1: 0}, 0, 0.0
        for g in range(n_games):
            rng = np.random.default_rng(base_seed + g)
            board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
            agent_p = 1 if (g % 2 == 0) else -1
            opp = _HexOpp(strength, base_seed + 100 + g)
            policy = policy_cls()
            step = 0
            if split == "ood":
                r1, c1 = int(rng.integers(1, 6)), int(rng.integers(1, 6))
                board[r1, c1] = 1
                while True:
                    r2, c2 = int(rng.integers(1, 6)), int(rng.integers(1, 6))
                    if board[r2, c2] == 0:
                        board[r2, c2] = -1
                        break
                step = 2
            turn, winner = 1, 0
            while winner == 0 and step < BOARD_SIZE * BOARD_SIZE:
                if turn == agent_p:
                    t0 = time.perf_counter()
                    try:
                        r, c = (int(v) for v in policy.select_move(board.copy(), agent_p, step))
                    except Exception as exc:
                        return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                    total_time += time.perf_counter() - t0
                    total_moves += 1
                    if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE and board[r, c] == 0):
                        winner = -agent_p
                        break
                    board[r, c] = agent_p
                else:
                    r, c = opp.select_move(board.copy(), turn)
                    board[r, c] = turn
                winner = _hex_winner(board)
                turn, step = -turn, step + 1
            won = 100.0 if winner == agent_p else 0.0
            per_game.append(won)
            games[agent_p] += 1
            wins[agent_p] += int(won > 0)
        return TaskEvalResult(
            self.name, split, float(np.mean(per_game)), per_game, (total_time / max(total_moves, 1)) * 1000.0,
            {"win_rate_as_P1_TB": round(wins[1] / max(games[1], 1) * 100.0, 1), "win_rate_as_P2_LR": round(wins[-1] / max(games[-1], 1) * 100.0, 1)},
        )


# ---------------------------------------------------------------------------
# 3. game_2048 (Stochastic 4x4 2048 under Adversarial 4-Tile Spawns)
# ---------------------------------------------------------------------------


def _slide_row_left(row: np.ndarray) -> tuple[np.ndarray, int]:
    nz = [int(v) for v in row if v > 0]
    out, gain, i = [], 0, 0
    while i < len(nz):
        if i + 1 < len(nz) and nz[i] == nz[i + 1]:
            merged = nz[i] * 2
            out.append(merged)
            gain += merged
            i += 2
        else:
            out.append(nz[i])
            i += 1
    out.extend([0] * (4 - len(out)))
    return np.array(out, dtype=np.int32), gain


def step_2048_board(board: np.ndarray, action: int) -> tuple[np.ndarray, int, bool]:
    """Apply action `0=Up, 1=Down, 2=Left, 3=Right`; return `(next_board, merge_gain, moved)`."""
    b = board.copy()
    if action == 0:
        b = b.T
    elif action == 1:
        b = b[::-1, :].T
    elif action == 3:
        b = b[:, ::-1]

    gain = 0
    out = np.empty_like(b)
    for r in range(4):
        out[r], g = _slide_row_left(b[r])
        gain += g

    if action == 0:
        out = out.T
    elif action == 1:
        out = out.T[::-1, :]
    elif action == 3:
        out = out[:, ::-1]
    return out, gain, not np.array_equal(out, board)


@register_task
class Game2048Task(BaseTask):
    name = "game_2048"
    track = "ctrl_game"
    domain = "Stochastic 4x4 2048 Snake-Expectimax"
    policy_class = "Game2048Policy"
    target_latency_ms = 2.5
    interface_hint = (
        "Define `class Game2048Policy` with `select_action(self, board: np.ndarray, step: int) -> int` in 0..3 "
        "(0=Up, 1=Down, 2=Left, 3=Right) on a 4x4 int32 board (`0, 2, 4, ..., 2048`; 320 moves max; OOD has 35% 4-spawns & tricky placements!)."
    )
    kit = (
        "HeuristicKit [4x4 2048 — Snake Monotonicity + 2-Ply Expectimax]:\n"
        "1. Lock highest tiles along a monotonic snake path `[[15,14,13,12],[8,9,10,11],[7,6,5,4],[0,1,2,3]]` on `log2(board)`.\n"
        "2. Reward empty cells + adjacent equal/smooth `log2` pairs, penalize monotonicity inversions, and average over sampled empty-cell 2/4 spawns (expectimax)!"
    )

    def diagnose_hints(self, diag: dict[str, Any]) -> list[str]:
        if diag.get("mean_max_tile", 0) < 512:
            return ["Max tile below 512! Combine a corner-locked snake weight matrix on `log2(board)` with empty-cell + smoothness bonuses & 2-ply expectimax."]
        return []

    def evaluate(self, module: Any, split: str = "id") -> TaskEvalResult:
        cls, err = self.get_policy_cls(module)
        if err:
            err.split = split
            return err
        ood = split == "ood"
        seeds = list(range(2100, 2112)) if not ood else list(range(2500, 2516))
        per_seed, max_tiles, moves, elapsed = [], [], 0, 0.0

        for s in seeds:
            rng = np.random.default_rng(s)
            board = np.zeros((4, 4), dtype=np.int32)
            for _ in range(2):
                emp = list(zip(*np.where(board == 0)))
                r, c = emp[int(rng.integers(len(emp)))]
                board[r, c] = 4 if rng.random() < (0.35 if ood else 0.10) else 2

            pol = cls()
            tot_gain = 0
            for step in range(320):
                legal = [a for a in range(4) if step_2048_board(board, a)[2]]
                if not legal:
                    break
                t0 = time.perf_counter()
                try:
                    a = int(pol.select_action(board.copy(), step))
                except Exception as exc:
                    return TaskEvalResult(self.name, split, error=f"Runtime error: {exc}")
                elapsed += time.perf_counter() - t0
                moves += 1
                if a not in legal:
                    a = legal[0]
                board, g, _ = step_2048_board(board, a)
                tot_gain += g

                emp = list(zip(*np.where(board == 0)))
                if not emp:
                    break
                if ood and len(emp) > 2 and rng.random() < 0.45:
                    # Semi-adversarial OOD spawn prefers corner/top rows when left exposed!
                    emp_sorted = sorted(emp, key=lambda rc: rc[0] + rc[1])
                    r, c = emp_sorted[int(rng.integers(min(3, len(emp_sorted))))]
                else:
                    r, c = emp[int(rng.integers(len(emp)))]
                board[r, c] = 4 if rng.random() < (0.35 if ood else 0.10) else 2

            mt = int(board.max())
            max_tiles.append(mt)
            tile_pts = 55.0 * min(1.0, max(0.0, math.log2(max(mt, 2)) - 4.0) / 6.0)
            score_pts = 45.0 * min(1.0, tot_gain / 7500.0)
            per_seed.append(float(np.clip(tile_pts + score_pts, 0.0, 100.0)))

        return TaskEvalResult(
            self.name, split, float(np.mean(per_seed)), per_seed, (elapsed / max(moves, 1)) * 1000.0,
            {"mean_max_tile": int(round(float(np.mean(max_tiles)))), "best_tile": int(max(max_tiles))},
        )
