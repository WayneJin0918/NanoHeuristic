"""Unit tests for NanoHeuristic 2.0 + Heuristic Learning Index (HLI) & SimpleTask SDK."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from nanoheuristic import (
    TASK_REGISTRY,
    LearningLedger,
    check_source_integrity,
    compute_hli,
    evaluate_suite,
    format_failure_slice,
    register_simple_task,
    run_audited_learning_session,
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


def test_hli_compliance_blocks_nn_weight_smuggling_and_ood_leakage() -> None:
    assert not check_source_integrity("import torch\n").passed
    assert not check_source_integrity("def f(x):\n    x.backward()\n").passed
    assert not check_source_integrity("LUT = [" + ",".join(["1"] * 2500) + "]\n").passed
    # Anti-weight-smuggling check: base64-encoded binary weight blob inside string literal
    smuggled_b64 = base64.b64encode(os.urandom(360)).decode("ascii")
    rep_smuggle = check_source_integrity(f'"""Docstring allowed."""\nWEIGHTS = "{smuggled_b64}"\n')
    assert not rep_smuggle.passed
    assert any("Anti-weight-smuggling" in v for v in rep_smuggle.violations)

    # Zero-OOD-Leakage audit & Capability Gate check
    src = "import numpy as np\nPARAMS = {'k': 1.5}\n"
    integ = check_source_integrity(src)
    assert integ.passed and integ.zlib_bytes > 10
    nn_opp = {"id_score": 75.0, "ood_score": 50.0, "weight_bytes": 400000, "params": 100000}

    leaked_ledger = LearningLedger("demo", "leaked", llm_tokens=3000, id_eval_trials=4, ood_eval_trials=1, verified=True)
    h_leak = compute_hli(
        integrity_passed=True, integrity_violations=[], source=src,
        code_bytes=integ.code_bytes, zlib_bytes=integ.zlib_bytes, ast_nodes=integ.ast_nodes,
        id_score=90.0, ood_score=85.0, speed_score=100.0, nn_opponent=nn_opp, ledger=leaked_ledger,
    )
    assert not h_leak.compliant and h_leak.hli == 0.0

    # Trivial stub cannot game parsimony + zero cost due to capability_gate = min(1, Q/45)
    stub_ledger = LearningLedger("demo", "seed", llm_tokens=100, id_eval_trials=1, ood_eval_trials=0, verified=True)
    h_stub = compute_hli(
        integrity_passed=True, integrity_violations=[], source=src,
        code_bytes=45, zlib_bytes=36, ast_nodes=12,
        id_score=5.0, ood_score=4.0, speed_score=100.0, nn_opponent=nn_opp, ledger=stub_ledger,
    )
    assert h_stub.compliant and h_stub.hli < 22.0

    # Compact + low-LCU heuristic decisively beats bloated + brute-force search at equal accuracy
    clean_ledger = LearningLedger("demo", "harness", llm_tokens=4000, id_eval_trials=8, learn_wall_sec=5.0, verified=True)
    brute_ledger = LearningLedger("demo", "brute", llm_tokens=600000, id_eval_trials=800, learn_wall_sec=900.0, verified=True)
    h_compact = compute_hli(
        integrity_passed=True, integrity_violations=[], source=src,
        code_bytes=1400, zlib_bytes=620, ast_nodes=240,
        id_score=88.0, ood_score=84.0, speed_score=100.0, nn_opponent=nn_opp, ledger=clean_ledger,
    )
    h_bloated = compute_hli(
        integrity_passed=True, integrity_violations=[], source=src,
        code_bytes=48000, zlib_bytes=18000, ast_nodes=8500,
        id_score=88.0, ood_score=84.0, speed_score=100.0, nn_opponent=nn_opp, ledger=brute_ledger,
    )
    assert h_compact.hli > h_bloated.hli + 20.0


def test_simple_task_sdk_and_audited_learning_loop(tmp_path: Path) -> None:
    register_simple_task(
        name="_tmp_quadratic_reg",
        track="discovery",
        domain="10-Line Plug-and-Play Task Onboarding Demo",
        policy_class="Solver",
        nn_opponent={"arch": "Demo MLP", "params": 60000, "weight_bytes": 240000, "id_score": 82.0, "ood_score": 58.0},
        eval_fn=lambda mod, split: (
            max(0.0, 100.0 - 40.0 * abs(mod.Solver().gain() - (2.0 if split == "id" else 2.05))),
            0.02,
            {"gain": mod.Solver().gain()},
        ),
        kit="HeuristicKit: tune PARAMS['g'] toward 2.0.",
    )
    try:
        sol = tmp_path / "_tmp_quadratic_reg.py"
        sol.write_text("PARAMS = {'g': 1.45}\nclass Solver:\n    def gain(self):\n        return PARAMS['g']\n", encoding="utf-8")
        out = run_audited_learning_session("_tmp_quadratic_reg", sol, llm_tokens=3200, mutation_rounds=1, autotune_rounds=2)
        assert out["autotune"]["improved"]
        assert out["ledger"]["ood_eval_trials"] == 0 and out["ledger"]["verified"]
        assert out["hli"]["compliant"] and out["hli"]["hli"] > 75.0
    finally:
        TASK_REGISTRY.pop("_tmp_quadratic_reg", None)


def test_seed_baseline_16arena_hli_and_saved_benchmarks() -> None:
    suite = evaluate_suite(BASELINE_DIR, tier="v0_seed", track="all", include_ood=True)
    assert len(suite["tasks"]) == 16
    assert suite["summary"]["mean_bytes"] <= 350
    assert suite["summary"]["compliant_tasks"] == 16
    for name, d in suite["tasks"].items():
        assert d["integrity"]["passed"] and d["hli"]["compliant"] and d["error"] is None
        brief = format_failure_slice(name, d, with_kit=True)
        assert "FailureSlicer" in brief and "HeuristicKit" in brief

    paths = sorted(BENCH_DIR.glob("v6*.json"))
    assert len(paths) == 3
    for p in paths:
        ok, msg = verify_submission(p)
        assert ok, msg
