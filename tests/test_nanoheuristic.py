"""Unit tests for NanoHeuristic 2.0 (16 Real Grand-Slam Code-vs-Neural-Net Arenas across 3 Tracks)."""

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


def test_16_arena_3_track_registry_with_nn_opponents() -> None:
    assert len(TASK_REGISTRY) == 16
    assert len(tasks_for_track("robotics")) == 9
    assert len(tasks_for_track("vision")) == 3
    assert len(tasks_for_track("discovery")) == 4
    for name, task in TASK_REGISTRY.items():
        nn = task.nn_opponent
        assert nn["params"] > 50000 and nn["weight_bytes"] > 200000, f"Invalid NN opponent for {name}"


def test_integrity_guard_blocks_neural_gd_and_measures_bytes() -> None:
    assert not check_source_integrity("import torch\n").passed
    assert not check_source_integrity("def f(x):\n    x.backward()\n").passed
    assert not check_source_integrity("LUT = [" + ",".join(["1"] * 2500) + "]\n").passed
    rep = check_source_integrity("import numpy as np\nPARAMS = {'k': 1.5}\n")
    assert rep.passed and rep.code_bytes > 10 and rep.parsimony_score == 100.0


def test_seed_baseline_16arena_duel_and_failure_slicer() -> None:
    suite = evaluate_suite(BASELINE_DIR, tier="v0_seed", track="all", include_ood=True)
    assert len(suite["tasks"]) == 16
    assert suite["summary"]["mean_bytes"] <= 350
    for name, d in suite["tasks"].items():
        assert d["integrity"]["passed"] and d["error"] is None
        assert d["compression_x"] > 500
        brief = format_failure_slice(name, d, with_kit=True)
        assert "FailureSlicer" in brief and "HeuristicKit" in brief


def test_saved_benchmarks_pass_verifier() -> None:
    paths = sorted(BENCH_DIR.glob("v5*.json"))
    assert len(paths) == 3
    for p in paths:
        ok, msg = verify_submission(p)
        assert ok, msg
