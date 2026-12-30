"""Code-vs-Neural-Net Duel Evaluator, Byte-Budget Accounting & AST IntegrityGuard.

Inspired by Jiayi Weng (@trinkle23897), "Beating Neural Nets with Code"
(https://trinkle23897.github.io/beating-neural-nets/ | https://github.com/Trinkle23897/beating-neural-nets).

Every pure-code heuristic is statically verified (`0` neural nets, `0` backprop/autograd, `0` external I/O),
measured in exact **Code Bytes** (`code_bytes`) and `SLOC`, and pitted head-to-head against a REAL
trained PyTorch Neural Network opponent on both Clean (`ID`) and Distribution-Shifted (`Blind OOD`) splits.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nanoheuristic.tasks import (
    TASK_REGISTRY,
    TRACKS,
    TaskEvalResult,
    get_nn_opponent,
    tasks_for_track,
)

BANNED_IMPORTS = frozenset({
    "torch", "tensorflow", "keras", "jax", "flax", "optax", "onnxruntime",
    "transformers", "timm", "lightgbm", "xgboost", "catboost",
    "requests", "urllib", "http", "socket", "openai", "anthropic", "google",
    "subprocess", "ctypes", "inspect", "importlib", "pickle", "shelve",
})
BANNED_CALLS = frozenset({"eval", "exec", "compile", "__import__", "open", "backward"})
BANNED_ATTRS = frozenset({"backward", "grad", "requires_grad", "__subclasses__", "__globals__", "__builtins__"})


def _effective_code_bytes(source: str) -> int:
    """Measure executable Python byte size (excluding comment lines & module docstring)."""
    lines = [ln.rstrip() for ln in source.splitlines() if (s := ln.strip()) and not s.startswith("#")]
    clean = "\n".join(lines)
    try:
        tree = ast.parse(source)
        if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str):
            doc_bytes = len(repr(tree.body[0].value.value).encode("utf-8"))
            return max(32, len(clean.encode("utf-8")) - doc_bytes)
    except SyntaxError:
        pass
    return len(clean.encode("utf-8"))


@dataclass
class IntegrityReport:
    passed: bool
    violations: list[str] = field(default_factory=list)
    sloc: int = 0
    code_bytes: int = 0
    ast_nodes: int = 0
    max_literal_container: int = 0
    parsimony_score: float = 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": self.violations,
            "sloc": self.sloc,
            "code_bytes": self.code_bytes,
            "ast_nodes": self.ast_nodes,
            "max_literal_container": self.max_literal_container,
            "parsimony_score": round(self.parsimony_score, 2),
        }


def check_source_integrity(source: str, max_literal_elems: int = 2000) -> IntegrityReport:
    """Statically verify zero-NN, zero-GD, zero-I/O, and anti-lookup-table compliance."""
    sloc = sum(1 for ln in source.splitlines() if (s := ln.strip()) and not s.startswith("#"))
    c_bytes = _effective_code_bytes(source)
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return IntegrityReport(False, [f"SyntaxError: {exc}"], sloc=sloc, code_bytes=c_bytes, parsimony_score=0.0)

    violations: list[str] = []
    ast_nodes = 0
    max_lit = 0

    for node in ast.walk(tree):
        ast_nodes += 1
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in BANNED_IMPORTS:
                    violations.append(f"Banned import `{a.name}`")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in BANNED_IMPORTS or "neural_network" in node.module:
                violations.append(f"Banned import-from `{node.module}`")
        elif isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else (
                node.func.attr if isinstance(node.func, ast.Attribute) else ""
            )
            if fn in BANNED_CALLS:
                violations.append(f"Banned call `{fn}()`")
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
            violations.append(f"Banned attribute `.{node.attr}`")
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
            n_el = len(node.keys) if isinstance(node, ast.Dict) else len(node.elts)
            max_lit = max(max_lit, n_el)

    if max_lit > max_literal_elems:
        violations.append(f"Anti-lookup-table violation: {max_lit} elements (limit {max_literal_elems})")

    parsimony = 100.0 if c_bytes <= 4500 else max(20.0, 100.0 - (c_bytes - 4500) / 120.0)
    return IntegrityReport(not violations, violations, sloc, c_bytes, ast_nodes, max_lit, parsimony)


def load_solution_module(path: str | Path) -> Any:
    p = Path(path).resolve()
    name = f"_nh_sol_{p.stem}_{abs(hash(str(p))) % 100000}"
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {p}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class HEvalReport:
    task_name: str
    track: str
    solution_path: str
    integrity: IntegrityReport
    nn_opponent: dict[str, Any] = field(default_factory=dict)
    id_result: TaskEvalResult | None = None
    ood_result: TaskEvalResult | None = None
    speed_score: float = 0.0
    nh_score: float = 0.0
    gen_gap: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        idr, oodr = self.id_result, self.ood_result
        id_sc = round(idr.score, 3) if idr else 0.0
        ood_sc = round(oodr.score, 3) if oodr else 0.0
        nn_id = float(self.nn_opponent.get("id_score", 0.0))
        nn_ood = float(self.nn_opponent.get("ood_score", 0.0))
        nn_bytes = int(self.nn_opponent.get("weight_bytes", 400000))
        c_bytes = max(1, self.integrity.code_bytes)
        return {
            "task_name": self.task_name,
            "track": self.track,
            "solution_path": self.solution_path,
            "integrity": self.integrity.to_dict(),
            "id_score": id_sc,
            "ood_score": ood_sc,
            "nn_opponent": self.nn_opponent,
            "id_vs_nn": round(id_sc - nn_id, 2),
            "ood_vs_nn": round(ood_sc - nn_ood, 2) if oodr else 0.0,
            "beats_nn_ood": bool(oodr and ood_sc >= nn_ood),
            "beats_nn_mean": bool(oodr and (id_sc + ood_sc) >= (nn_id + nn_ood)),
            "compression_x": round(nn_bytes / c_bytes, 1),
            "gen_gap": round(self.gen_gap, 3),
            "speed_score": round(self.speed_score, 2),
            "parsimony_score": round(self.integrity.parsimony_score, 2),
            "nh_score": round(self.nh_score, 3),
            "id_latency_ms": round(idr.latency_ms, 4) if idr else 0.0,
            "ood_latency_ms": round(oodr.latency_ms, 4) if oodr else 0.0,
            "id_diagnostics": idr.diagnostics if idr else {},
            "ood_diagnostics": oodr.diagnostics if oodr else {},
            "id_per_seed": idr.per_seed_scores if idr else [],
            "ood_per_seed": oodr.per_seed_scores if oodr else [],
            "error": (idr.error if idr and idr.error else None) or (oodr and oodr.error or None),
        }


def evaluate_solution(task_name: str, solution_path: str | Path, include_ood: bool = True) -> HEvalReport:
    """Evaluate a pure-code solution against `task_name` and its trained PyTorch Neural Network opponent."""
    if task_name not in TASK_REGISTRY:
        raise ValueError(f"Unknown task `{task_name}`. Available: {list(TASK_REGISTRY)}")
    task = TASK_REGISTRY[task_name]
    nn_opp = get_nn_opponent(task_name)
    path = Path(solution_path)
    integrity = check_source_integrity(path.read_text(encoding="utf-8"))
    if not integrity.passed:
        return HEvalReport(task_name, task.track, str(path), integrity, nn_opp)

    try:
        mod = load_solution_module(path)
    except Exception as exc:
        return HEvalReport(task_name, task.track, str(path), integrity, nn_opp, TaskEvalResult(task_name, "id", error=f"Import error: {exc}"))

    id_res = task.evaluate(mod, split="id")
    ood_res = task.evaluate(mod, split="ood") if include_ood else None
    if id_res.error or (ood_res and ood_res.error):
        return HEvalReport(task_name, task.track, str(path), integrity, nn_opp, id_res, ood_res)

    lat = ood_res.latency_ms if ood_res else id_res.latency_ms
    speed = 100.0 if lat <= task.target_latency_ms else max(0.0, 100.0 / (1.0 + 0.5 * (lat / task.target_latency_ms - 1.0)))
    if ood_res:
        nh = 0.35 * id_res.score + 0.45 * ood_res.score + 0.10 * speed + 0.10 * integrity.parsimony_score
        gap = id_res.score - ood_res.score
    else:
        nh = 0.80 * id_res.score + 0.10 * speed + 0.10 * integrity.parsimony_score
        gap = 0.0
    return HEvalReport(task_name, task.track, str(path), integrity, nn_opp, id_res, ood_res, speed, nh, gap)


def _agg(items: list[dict[str, Any]], include_ood: bool) -> dict[str, Any]:
    if not items:
        return {"mean_id": 0.0, "mean_ood": 0.0, "nn_mean_id": 0.0, "nn_mean_ood": 0.0, "mean_nh": 0.0, "mean_sloc": 0.0, "mean_bytes": 0, "nn_ood_wins": 0, "total_tasks": 0}
    n = len(items)
    ids = sum(d["id_score"] for d in items)
    oods = sum(d["ood_score"] for d in items) if include_ood else 0.0
    nn_ids = sum(d["nn_opponent"]["id_score"] for d in items)
    nn_oods = sum(d["nn_opponent"]["ood_score"] for d in items)
    nhs = sum(d["nh_score"] for d in items)
    slocs = sum(d["integrity"]["sloc"] for d in items)
    cbytes = sum(d["integrity"]["code_bytes"] for d in items)
    nn_bytes = sum(d["nn_opponent"]["weight_bytes"] for d in items)
    wins_ood = sum(1 for d in items if d.get("beats_nn_ood"))
    wins_mean = sum(1 for d in items if d.get("beats_nn_mean"))
    return {
        "mean_id": round(ids / n, 2),
        "mean_ood": round(oods / n, 2) if include_ood else 0.0,
        "nn_mean_id": round(nn_ids / n, 2),
        "nn_mean_ood": round(nn_oods / n, 2),
        "ood_margin_vs_nn": round((oods - nn_oods) / n, 2) if include_ood else 0.0,
        "mean_nh": round(nhs / n, 2),
        "mean_gen_gap": round((ids - oods) / n, 2) if include_ood else 0.0,
        "mean_sloc": round(slocs / n, 1),
        "mean_bytes": int(round(cbytes / n)),
        "mean_nn_bytes": int(round(nn_bytes / n)),
        "compression_x": round(nn_bytes / max(cbytes, 1), 1),
        "nn_ood_wins": wins_ood,
        "nn_mean_wins": wins_mean,
        "total_tasks": n,
    }


def evaluate_suite(sol_dir: str | Path, tier: str = "", track: str = "all", include_ood: bool = True) -> dict[str, Any]:
    """Evaluate all tasks in `sol_dir` head-to-head against Trained PyTorch Neural Network Opponents."""
    root = Path(sol_dir)
    tasks_out: dict[str, Any] = {}
    for name in tasks_for_track(track):
        p = root / f"{name}.py"
        if p.exists():
            tasks_out[name] = evaluate_solution(name, p, include_ood=include_ood).to_dict()

    all_vals = list(tasks_out.values())
    return {
        "benchmark": "NanoHeuristic-2.0-CodeVsNN",
        "tier": tier or root.name,
        "track": track,
        "tasks": tasks_out,
        "track_summaries": {trk: _agg([d for d in all_vals if d["track"] == trk], include_ood) for trk in TRACKS},
        "summary": _agg(all_vals, include_ood),
    }


def verify_submission(json_path: str | Path) -> tuple[bool, str]:
    """Validate a community submission JSON against NanoHeuristic IntegrityGuard."""
    p = Path(json_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if missing := ({"tier", "tasks", "summary"} - set(data)):
        return False, f"FAIL: missing top-level keys {missing}"
    expected = tasks_for_track(data.get("track", "all"))
    for name in expected:
        t = data["tasks"].get(name)
        if not t:
            return False, f"FAIL: missing task `{name}`"
        if not t.get("integrity", {}).get("passed", False):
            return False, f"FAIL: `{name}` failed IntegrityGuard: {t.get('integrity', {}).get('violations')}"
    s = data["summary"]
    return True, f"PASS: `{p}` verified ({s.get('nn_ood_wins', 0)}/{s.get('total_tasks', 12)} OOD wins vs PyTorch NNs, Mean Bytes={s.get('mean_bytes', 0)} B)."
