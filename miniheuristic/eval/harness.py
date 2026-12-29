"""H-Eval: 5-Pillar Heuristic Learning Evaluation Harness.

Computes the composite MiniHeuristic Score (MH-Score):
    MH-Score = 0.35 * ID + 0.45 * OOD + 0.10 * SpeedScore + 0.10 * ParsimonyScore
gated by IntegrityGuard (any violation -> 0.0).

Notice that OOD generalization (45%) outweighs ID dev score (35%) to explicitly penalize
dev-seed overfitting, shortcut memorization, and brittle lookup rules.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from miniheuristic.eval.integrity import IntegrityReport, check_file_integrity
from miniheuristic.tasks import TASK_REGISTRY, TaskEvalResult


@dataclass
class HEvalReport:
    task_name: str
    solution_path: str
    integrity: IntegrityReport
    id_result: TaskEvalResult | None
    ood_result: TaskEvalResult | None
    speed_score: float
    mh_score: float
    gen_gap: float  # ID - OOD (positive means overfitting / shift drop)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "solution_path": str(self.solution_path),
            "integrity": self.integrity.to_dict(),
            "id_score": round(self.id_result.score, 3) if self.id_result else 0.0,
            "ood_score": round(self.ood_result.score, 3) if self.ood_result else 0.0,
            "gen_gap": round(self.gen_gap, 3),
            "speed_score": round(self.speed_score, 2),
            "parsimony_score": round(self.integrity.parsimony_score, 2),
            "mh_score": round(self.mh_score, 3),
            "id_latency_ms": round(self.id_result.latency_ms, 4) if self.id_result else 0.0,
            "ood_latency_ms": round(self.ood_result.latency_ms, 4) if self.ood_result else 0.0,
            "id_diagnostics": self.id_result.diagnostics if self.id_result else {},
            "ood_diagnostics": self.ood_result.diagnostics if self.ood_result else {},
            "id_per_seed": self.id_result.per_seed_scores if self.id_result else [],
            "ood_per_seed": self.ood_result.per_seed_scores if self.ood_result else [],
            "error": (
                (self.id_result.error if self.id_result and self.id_result.error else None)
                or (self.ood_result.error if self.ood_result and self.ood_result.error else None)
            ),
        }


def load_solution_module(path: str | Path, module_name: str | None = None) -> Any:
    p = Path(path).resolve()
    mod_name = module_name or f"_mh_sol_{p.stem}_{abs(hash(str(p))) % 100000}"
    spec = importlib.util.spec_from_file_location(mod_name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def compute_speed_score(latency_ms: float, target_latency_ms: float) -> float:
    """100.0 if latency <= target, smooth hyperbolic decay above target."""
    if latency_ms <= 0.0:
        return 100.0
    if latency_ms <= target_latency_ms:
        return 100.0
    ratio = latency_ms / target_latency_ms
    return float(max(0.0, min(100.0, 100.0 / (1.0 + 0.5 * (ratio - 1.0)))))


def evaluate_solution(
    task_name: str,
    solution_path: str | Path,
    include_ood: bool = True,
) -> HEvalReport:
    """Run H-Eval on a single task and solution file.

    Set `include_ood=False` during optimization loops so the optimizer NEVER sees OOD!
    """
    if task_name not in TASK_REGISTRY:
        raise ValueError(f"Unknown task `{task_name}`. Choose from {list(TASK_REGISTRY.keys())}")
    task = TASK_REGISTRY[task_name]
    path = Path(solution_path)
    integrity = check_file_integrity(path)
    if not integrity.passed:
        return HEvalReport(
            task_name=task_name,
            solution_path=str(path),
            integrity=integrity,
            id_result=None,
            ood_result=None,
            speed_score=0.0,
            mh_score=0.0,
            gen_gap=0.0,
        )

    try:
        mod = load_solution_module(path)
    except Exception as exc:
        err_res = TaskEvalResult(task_name, "id", 0.0, [], 0.0, error=f"Import error: {exc}")
        return HEvalReport(
            task_name=task_name,
            solution_path=str(path),
            integrity=integrity,
            id_result=err_res,
            ood_result=None,
            speed_score=0.0,
            mh_score=0.0,
            gen_gap=0.0,
        )

    id_res = task.evaluate(mod, split="id")
    ood_res = task.evaluate(mod, split="ood") if include_ood else None

    if id_res.error or (ood_res is not None and ood_res.error):
        return HEvalReport(
            task_name=task_name,
            solution_path=str(path),
            integrity=integrity,
            id_result=id_res,
            ood_result=ood_res,
            speed_score=0.0,
            mh_score=0.0,
            gen_gap=0.0,
        )

    lat = ood_res.latency_ms if ood_res is not None else id_res.latency_ms
    speed_score = compute_speed_score(lat, task.target_latency_ms)

    if ood_res is not None:
        mh_score = (
            0.35 * id_res.score
            + 0.45 * ood_res.score
            + 0.10 * speed_score
            + 0.10 * integrity.parsimony_score
        )
        gen_gap = id_res.score - ood_res.score
    else:
        # Dev-only proxy score during optimization
        mh_score = 0.80 * id_res.score + 0.10 * speed_score + 0.10 * integrity.parsimony_score
        gen_gap = 0.0

    return HEvalReport(
        task_name=task_name,
        solution_path=str(path),
        integrity=integrity,
        id_result=id_res,
        ood_result=ood_res,
        speed_score=speed_score,
        mh_score=mh_score,
        gen_gap=gen_gap,
    )
