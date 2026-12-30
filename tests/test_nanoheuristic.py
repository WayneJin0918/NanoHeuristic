"""Unit tests for NanoHeuristic (8 tasks: 4 Dexterous/Embodied + 4 Classic, H-Eval, IntegrityGuard)."""

from __future__ import annotations

from pathlib import Path

from nanoheuristic import (
    TASK_REGISTRY,
    check_source_integrity,
    evaluate_suite,
    format_failure_slice,
    tasks_for_track,
    verify_submission,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "nanoheuristic" / "solutions" / "baseline"
BENCH_DIR = ROOT / "benchmarks"


def test_track_registry_has_4_dex_and_4_classic() -> None:
    assert len(TASK_REGISTRY) == 8
    assert len(tasks_for_track("dex")) == 4
    assert len(tasks_for_track("classic")) == 4


def test_integrity_guard_blocks_neural_gd_and_lut() -> None:
    assert not check_source_integrity("import torch\n").passed
    assert not check_source_integrity("def f(x):\n    x.backward()\n").passed
    assert not check_source_integrity("LUT = [" + ",".join(["1"] * 2500) + "]\n").passed
    rep = check_source_integrity("import numpy as np\nPARAMS = {'k': 1.5}\n")
    assert rep.passed and rep.parsimony_score == 100.0


def test_nano_baseline_8task_suite_and_failure_slicer() -> None:
    suite = evaluate_suite(BASELINE_DIR, tier="nano_baseline", track="all", include_ood=True)
    assert len(suite["tasks"]) == 8
    assert suite["summary"]["mean_sloc"] <= 20.0  # true Nano baseline!
    for name, d in suite["tasks"].items():
        assert d["integrity"]["passed"] and d["error"] is None
        brief = format_failure_slice(name, d, with_kit=True)
        assert "FailureSlicer" in brief and "HeuristicKit" in brief


def test_saved_benchmarks_pass_verifier() -> None:
    for p in sorted(BENCH_DIR.glob("v1*.json")):
        ok, msg = verify_submission(p)
        assert ok, msg
