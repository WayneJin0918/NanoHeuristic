"""Optimization Stack: FailureSlicer diagnostics & derivative-free AutoTuner (ID-only)."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from nanoheuristic.eval import load_solution_module
from nanoheuristic.tasks import TASK_REGISTRY


def format_failure_slice(task_name: str, report_dict: dict[str, Any], with_kit: bool = False) -> str:
    """Turn an ID-only H-Eval report into a structured diagnostic brief (zero OOD leakage)."""
    task = TASK_REGISTRY[task_name]
    sloc = report_dict.get("integrity", {}).get("sloc", 0)
    lines = [
        f"=== FailureSlicer Diagnostic [{task_name}] ===",
        f"ID Score: {report_dict.get('id_score', 0.0):.2f}/100 | SLOC: {sloc} | Latency: {report_dict.get('id_latency_ms', 0.0):.3f} ms",
    ]
    if err := report_dict.get("error"):
        lines.append(f"CRITICAL ERROR: {err}")
        return "\n".join(lines)
    if not report_dict.get("integrity", {}).get("passed", True):
        lines.append(f"INTEGRITY VIOLATIONS: {report_dict['integrity']['violations']}")
        return "\n".join(lines)

    diag = report_dict.get("id_diagnostics", {})
    lines.append(f"Raw ID Diagnostics: {json.dumps(diag, ensure_ascii=False)}")
    if hints := task.diagnose_hints(diag):
        lines.append("Actionable Structural Hints:")
        lines.extend(f"  - {h}" for h in hints)
    if with_kit and task.kit:
        lines.append("\n" + task.kit)
    return "\n".join(lines)


def autotune_params(
    task_name: str,
    solution_path: str | Path,
    max_rounds: int = 2,
    write_back: bool = True,
) -> dict[str, Any]:
    """Derivative-free coordinate search on module-level `PARAMS = {...}` (ID split ONLY)."""
    path = Path(solution_path)
    mod = load_solution_module(path)
    params = getattr(mod, "PARAMS", None)
    if not isinstance(params, dict) or not params:
        return {"tuned": False, "reason": "No module-level numeric `PARAMS` dict found."}

    keys = [k for k, v in params.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not keys:
        return {"tuned": False, "reason": "No numeric entries in `PARAMS`."}

    task = TASK_REGISTRY[task_name]
    base = task.evaluate(mod, split="id")
    if base.error:
        return {"tuned": False, "reason": f"Base eval failed: {base.error}"}

    best_score, best_params, calls = base.score, copy.deepcopy(params), 1
    for frac in (0.35, 0.15)[:max_rounds]:
        for k in keys:
            orig = best_params[k]
            is_int = isinstance(orig, int)
            step = max(1, int(round(abs(orig) * frac))) if is_int else max(0.05, abs(orig) * frac)
            for mult in (1.0, -1.0):
                cand = int(round(orig + mult * step)) if is_int else (orig + mult * step)
                if orig > 0 and cand <= 0:
                    continue
                mod.PARAMS[k] = cand
                res = task.evaluate(mod, split="id")
                calls += 1
                if not res.error and res.score > best_score + 0.05:
                    best_score = res.score
                    best_params[k] = orig = cand
                else:
                    mod.PARAMS[k] = best_params[k]

    improved = best_score > base.score + 0.05
    if improved and write_back:
        src = path.read_text(encoding="utf-8")
        new_src, n = re.subn(r"PARAMS\s*=\s*\{[^}]*\}", "PARAMS = " + json.dumps(best_params, indent=4), src, count=1, flags=re.S)
        if n == 1:
            path.write_text(new_src, encoding="utf-8")

    return {
        "tuned": True,
        "improved": improved,
        "before_id_score": round(base.score, 3),
        "after_id_score": round(best_score, 3),
        "eval_calls": calls,
        "best_params": best_params,
    }
