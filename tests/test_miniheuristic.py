"""Unit tests for MiniHeuristic tasks, IntegrityGuard, H-Eval, and optimizer stack."""

from __future__ import annotations

from pathlib import Path

from miniheuristic import (
    TASK_REGISTRY,
    check_source_integrity,
    evaluate_suite,
    format_failure_slice,
    verify_submission,
)

ROOT = Path(__file__).resolve().parents[1]
NAIVE_DIR = ROOT / "miniheuristic" / "solutions" / "naive"
BENCH_DIR = ROOT / "benchmarks"


def test_integrity_guard_blocks_neural_gd_and_lut() -> None:
    assert not check_source_integrity("import torch\n").passed
    assert not check_source_integrity("def f(x):\n    x.backward()\n").passed
    assert not check_source_integrity("LUT = [" + ",".join(["1"] * 2500) + "]\n").passed


def test_integrity_guard_allows_clean_numpy() -> None:
    rep = check_source_integrity("import numpy as np\nPARAMS = {'k': 1.5}\n")
    assert rep.passed and rep.parsimony_score == 100.0


def test_all_tasks_suite_and_failure_slicer() -> None:
    suite = evaluate_suite(NAIVE_DIR, tier="baseline_naive", include_ood=True)
    assert set(suite["tasks"]) == set(TASK_REGISTRY)
    assert 30.0 <= suite["summary"]["mean_mh"] <= 31.0
    for name, d in suite["tasks"].items():
        assert d["integrity"]["passed"] and d["error"] is None
        brief = format_failure_slice(name, d, with_kit=True)
        assert "FailureSlicer" in brief and "HeuristicKit" in brief


def test_saved_benchmarks_pass_verifier() -> None:
    for p in sorted(BENCH_DIR.glob("v0*.json")):
        ok, msg = verify_submission(p)
        assert ok, msg
