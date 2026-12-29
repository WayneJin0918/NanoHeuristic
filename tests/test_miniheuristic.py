"""Unit tests for MiniHeuristic tasks, IntegrityGuard, H-Eval, and optimizer stack."""

from __future__ import annotations

from pathlib import Path

from miniheuristic.eval.harness import evaluate_solution
from miniheuristic.eval.integrity import check_source_integrity
from miniheuristic.opt.harness_opt import HEURISTIC_KIT, format_failure_slice
from miniheuristic.tasks import TASK_REGISTRY

ROOT = Path(__file__).resolve().parents[1]
NAIVE_DIR = ROOT / "miniheuristic" / "solutions" / "naive"


def test_integrity_guard_blocks_neural_and_gd() -> None:
    bad_nn = "import torch\nimport torch.nn as nn\nclass Policy:\n    pass\n"
    rep = check_source_integrity(bad_nn)
    assert not rep.passed
    assert any("torch" in v for v in rep.violations)

    bad_gd = "def train(x):\n    x.backward()\n"
    rep2 = check_source_integrity(bad_gd)
    assert not rep2.passed
    assert any("backward" in v for v in rep2.violations)

    bad_lut = "LUT = [" + ", ".join(["1"] * 2500) + "]\n"
    rep3 = check_source_integrity(bad_lut)
    assert not rep3.passed
    assert any("lookup-table" in v.lower() for v in rep3.violations)


def test_integrity_guard_allows_clean_numpy() -> None:
    clean = "import numpy as np\nPARAMS = {'k': 1.5}\ndef f(x):\n    return float(np.clip(x, -1, 1))\n"
    rep = check_source_integrity(clean)
    assert rep.passed
    assert rep.parsimony_score == 100.0


def test_all_tasks_naive_eval_and_diagnostics() -> None:
    for task_name in TASK_REGISTRY:
        sol = NAIVE_DIR / f"{task_name}.py"
        assert sol.exists()
        rep = evaluate_solution(task_name, sol, include_ood=True)
        d = rep.to_dict()
        assert d["integrity"]["passed"]
        assert d["error"] is None
        assert 0.0 <= d["id_score"] <= 100.0
        assert 0.0 <= d["ood_score"] <= 100.0
        assert 0.0 <= d["mh_score"] <= 100.0
        brief = format_failure_slice(task_name, d)
        assert "FailureSlicer" in brief
        assert task_name in HEURISTIC_KIT
