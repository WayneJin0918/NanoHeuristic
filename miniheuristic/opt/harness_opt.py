"""MiniHeuristic Optimization Stack for Small-Model Empowerment.

Why do small models lag behind frontier models (like 6.3 Astra) in Heuristic Learning?
We identify 4 structural bottlenecks and provide drop-in engineering primitives to fix them:

1. FailureSlicer: Turns a bare scalar score into a structured diagnostic brief
   (worst failure modes, confusion pairs, bottleneck hints) so small models don't have
   to invert a single number into an algorithmic hypothesis.
2. AutoTuner (Structure-Parameter Separation): Lets the model expose `PARAMS = {...}`
   and automatically runs derivative-free coordinate / pattern search on the ID split
   (zero gradient descent!). The LLM designs *structure*; math tunes *constants*.
3. EvolutionArchive (MAP-Elites / Rollback): Tracks every candidate by (id_score, sloc),
   prevents regressions, and surfaces the top-2 distinct parents for crossover.
4. HeuristicKit: Concise non-neural algorithmic primitive playbook per domain.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from miniheuristic.eval.harness import load_solution_module
from miniheuristic.tasks import TASK_REGISTRY


def format_failure_slice(task_name: str, report_dict: dict[str, Any]) -> str:
    """Generate a compact, actionable diagnostic brief from an ID-only H-Eval report."""
    id_score = report_dict.get("id_score", 0.0)
    diag = report_dict.get("id_diagnostics", {})
    err = report_dict.get("error")
    sloc = report_dict.get("integrity", {}).get("sloc", 0)
    lat = report_dict.get("id_latency_ms", 0.0)

    lines = [
        f"=== FailureSlicer Diagnostic [{task_name}] ===",
        f"ID Score: {id_score:.2f}/100 | SLOC: {sloc} | Latency: {lat:.3f} ms/step",
    ]
    if err:
        lines.append(f"CRITICAL ERROR: {err}")
        return "\n".join(lines)

    if not report_dict.get("integrity", {}).get("passed", True):
        lines.append(f"INTEGRITY VIOLATIONS: {report_dict['integrity']['violations']}")
        return "\n".join(lines)

    lines.append(f"Raw ID Diagnostics: {json.dumps(diag, ensure_ascii=False)}")

    # Domain-specific actionable bottlenecks (zero OOD leakage!)
    hints: list[str] = []
    if task_name == "control_pendulum":
        if diag.get("oob_rate", 0) > 0.1:
            hints.append("High out-of-bounds rate: add cart-centering potential or soft boundary barrier when |x| > 1.3.")
        if diag.get("swingup_fail_rate", 0) > 0.1 or diag.get("mean_upright_frac", 0) < 0.65:
            hints.append("Slow/failed swing-up: use energy-shaping u ~ k_e * (E - E_target) * cos(theta) * theta_dot before switching to upright LQR/PD.")
        if diag.get("mean_upright_pos_err") is not None and diag["mean_upright_pos_err"] > 0.35:
            hints.append("Upright tracking error is high: include (x - target_x) and (x_dot - target_vx) in the upright LQR/PD law.")
    elif task_name == "vision_shapetex":
        s_acc = diag.get("shape_acc", 0)
        t_acc = diag.get("texture_acc", 0)
        if s_acc < 80:
            hints.append("Shape accuracy is low: segment foreground vs background (e.g. border-median distance), compute shift/rotation-tolerant radial/moment/HOG features.")
        if t_acc < 80:
            hints.append("Texture accuracy is low: extract multi-orientation gradient / 2D FFT / local patch autocorrelation features inside the foreground.")
        hints.append("Avoid relying heavily on raw RGB color averages (color shortcuts break under shift); combine normalized shape + texture features with closed-form Ridge regression (X^T X + lambda I)^-1 X^T Y.")
    elif task_name == "game_hexgrid":
        if diag.get("illegal_moves", 0) > 0:
            hints.append("Illegal move detected! Always verify board[r, c] == 0.")
        if diag.get("win_rate_as_P2_LR", 0) < diag.get("win_rate_as_P1_TB", 0) - 15:
            hints.append("Weaker as Player -1 (Left-Right): ensure evaluation is symmetric (transpose board or handle both directions identically).")
        hints.append("Use 0-1 Dijkstra shortest-path / two-distance resistance + virtual bridge defense + 2-ply alpha-beta on top-K candidate cells.")
    elif task_name == "plan_logistics":
        if diag.get("battery_death_rate", 0) > 5.0:
            hints.append("Battery deaths occurring! Always check `dist_to_target + dist_from_target_to_nearest_charger + margin <= battery` before committing; detour to charger early.")
        if diag.get("mean_wall_bumps", 0) > 1.0:
            hints.append("Wall bumps occurring! Maintain a persistent discovered-wall grid across steps and run BFS/A* on known free cells.")
        if diag.get("late_rate", 0) > 15.0 or diag.get("undelivered_rate", 0) > 15.0:
            hints.append("Deliveries missed/late: prioritize urgent deadlines (slack = deadline - step - bfs_dist) and batch up to capacity=2 packages along shared routes.")

    if hints:
        lines.append("Actionable Structural Hints:")
        for h in hints:
            lines.append(f"  - {h}")
    return "\n".join(lines)


def autotune_params_on_id(
    task_name: str,
    solution_path: str | Path,
    max_rounds: int = 2,
    write_back: bool = True,
) -> dict[str, Any]:
    """Derivative-free coordinate pattern search on module-level `PARAMS = {...}` using ID split ONLY.

    Zero neural networks, zero gradient descent. Frees small models from wasting iterations
    hand-tweaking scalar constants.
    """
    path = Path(solution_path)
    mod = load_solution_module(path)
    params = getattr(mod, "PARAMS", None)
    if not isinstance(params, dict) or not params:
        return {"tuned": False, "reason": "No module-level numeric `PARAMS` dict found."}

    numeric_keys = [k for k, v in params.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not numeric_keys:
        return {"tuned": False, "reason": "No numeric entries in `PARAMS`."}

    task = TASK_REGISTRY[task_name]
    base_res = task.evaluate(mod, split="id")
    if base_res.error:
        return {"tuned": False, "reason": f"Base eval failed: {base_res.error}"}

    best_score = base_res.score
    best_params = copy.deepcopy(params)
    eval_calls = 1

    scales = [0.35, 0.15]
    for r_idx in range(min(max_rounds, len(scales))):
        frac = scales[r_idx]
        for key in numeric_keys:
            orig_val = best_params[key]
            is_int = isinstance(orig_val, int)
            step = max(1, int(round(abs(orig_val) * frac))) if is_int else max(0.05, abs(orig_val) * frac)

            for mult in (1.0, -1.0):
                cand = orig_val + mult * step
                if is_int:
                    cand = int(round(cand))
                # Keep positive parameters positive if originally > 0
                if orig_val > 0 and cand <= 0:
                    continue
                mod.PARAMS[key] = cand
                res = task.evaluate(mod, split="id")
                eval_calls += 1
                if not res.error and res.score > best_score + 0.05:
                    best_score = res.score
                    best_params[key] = cand
                    orig_val = cand
                else:
                    mod.PARAMS[key] = best_params[key]

    improved = best_score > base_res.score + 0.05
    if improved and write_back:
        src = path.read_text(encoding="utf-8")
        # Replace `PARAMS = { ... }` block cleanly
        formatted = "PARAMS = " + json.dumps(best_params, indent=4)
        new_src, count = re.subn(
            r"PARAMS\s*=\s*\{[^}]*\}",
            formatted,
            src,
            count=1,
            flags=re.S,
        )
        if count == 1:
            path.write_text(new_src, encoding="utf-8")

    return {
        "tuned": True,
        "improved": improved,
        "before_id_score": round(base_res.score, 3),
        "after_id_score": round(best_score, 3),
        "eval_calls": eval_calls,
        "best_params": best_params,
    }


@dataclass
class ArchiveEntry:
    iteration: int
    code_path: str
    id_score: float
    sloc: int
    note: str = ""


@dataclass
class EvolutionArchive:
    """Simple MAP-Elites / rollback archive keeping the best candidate per parsimony bucket."""

    entries: list[ArchiveEntry] = field(default_factory=list)

    def add(self, entry: ArchiveEntry) -> bool:
        self.entries.append(entry)
        best = self.best()
        return best is not None and best.iteration == entry.iteration

    def best(self) -> ArchiveEntry | None:
        if not self.entries:
            return None
        return max(self.entries, key=lambda e: (e.id_score, -e.sloc))

    def summary(self) -> list[dict[str, Any]]:
        return [
            {
                "iteration": e.iteration,
                "id_score": round(e.id_score, 3),
                "sloc": e.sloc,
                "note": e.note,
            }
            for e in self.entries
        ]


HEURISTIC_KIT: dict[str, str] = {
    "control_pendulum": (
        "HeuristicKit [Continuous Control]:\n"
        "1. Energy-shaping swing-up: mechanical energy E = 0.5*I*theta_dot^2 + m*g*L*(cos(theta)-1); "
        "pump energy with u ~ k_e * (E_des - E) * sign(theta_dot * cos(theta)) plus gentle cart-centering -k_xc * x - k_vc * x_dot.\n"
        "2. Smooth handoff to upright LQR/PD when cos(theta) > 0.80: "
        "u = k_th * sin(theta) + k_thd * theta_dot + k_x * (x - target_x) + k_v * (x_dot - target_vx).\n"
        "3. Expose key gains in module-level `PARAMS = {...}` so AutoTuner can optimize constants automatically."
    ),
    "vision_shapetex": (
        "HeuristicKit [Non-Neural Vision]:\n"
        "1. Illumination/color-shift robustness: use grayscale/luminance + border-median foreground mask.\n"
        "2. Shape features: foreground area ratio, radial distance histogram (rotation-invariant!), Hu-like central moments, edge orientation histogram.\n"
        "3. Texture features: multi-scale gradient magnitudes, 2D FFT radial+angular power spectrum inside foreground, local patch autocorrelation.\n"
        "4. Classifier: standardize features + closed-form Ridge regression W = solve(X^T X + reg*I, X^T Y_onehot) or RBF/cosine kernel ridge (zero GD!).\n"
        "5. Expose hyperparameters (e.g. ridge `reg`, feature weights) in `PARAMS = {...}`."
    ),
    "game_hexgrid": (
        "HeuristicKit [Adversarial Game & Search]:\n"
        "1. Fast 0-1 Dijkstra shortest-path distance (or two-distance / electrical resistance) for both players.\n"
        "2. Virtual connections (Hex bridges): detect two-bridge patterns `(r-1,c+2)` etc. and immediately defend if opponent threatens one carrier.\n"
        "3. Candidate pruning + 2-ply alpha-beta search on top-K moves sorted by 1-ply resistance delta + centrality.\n"
        "4. Handle P1 (top-bottom) and P-1 (left-right) symmetrically (e.g. transpose board when player == -1).\n"
        "5. Expose heuristic weights in `PARAMS = {...}`."
    ),
    "plan_logistics": (
        "HeuristicKit [Long-Horizon Planning]:\n"
        "1. Persistent Fog-of-War Map: keep a self.known_walls set updated every step from `obs['local_walls']`.\n"
        "2. Exact shortest-path BFS on the known grid (re-plan dynamically whenever a new wall blocks the path).\n"
        "3. Battery Safety Invariant: before moving to a target, verify `bfs_dist(pos, target) + min_charger_dist(target) + safety_margin <= battery`; else route to nearest reachable charger immediately.\n"
        "4. Multi-package Scheduling: score candidate pickups/dropoffs by deadline slack (`deadline - step - dist`), proximity, and capacity=2 batching.\n"
        "5. Expose weights (`safety_margin`, `urgency_weight`, `dropoff_bonus`) in `PARAMS = {...}`."
    ),
}
