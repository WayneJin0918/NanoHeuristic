"""Heuristic Learning Index (HLI) & Audited LearningLedger Evaluation System.

Evaluates Heuristic Learning holistically across 3 orthogonal axes + 1 strict Compliance Gate:
  1. Compliance Gate `G_comp in {0, 1}` (合规):
     - Static AST Zero-NN / Zero-Autograd / Zero-I/O Sandbox
     - Anti-Weight-Smuggling Entropy & Lookup-Table MDL Guard
     - Zero-OOD-Leakage Learning Process Audit (`ood_eval_trials == 0` + SHA-256 binding)
  2. Final Effectiveness `HLI-Q in [0, 100]` (55% weight · 最终效果):
     - OOD-prioritized capability (`0.35 * ID + 0.65 * Blind_OOD`)
     - Direct Neural-Net Duel Ratio (`Q_code / Q_pytorch_nn`) + Real-Time Latency Score
  3. Program Size & Code Parsimony `HLI-P in [0, 100]` (25% weight · 程序大小与代码量):
     - Joint Minimum-Description-Length (MDL) decay over `code_bytes`, `zlib_bytes`, and `ast_nodes`
  4. Learning Process Economy `HLI-E in [0, 100]` (20% weight · Learning 过程总消耗):
     - Normalized Learning Cost Units (`LCU = llm_tokens/4000 + id_eval_trials/8 + learn_wall_sec/15`)

Composite Index (with capability gate `min(1, HLI_Q / 45)` preventing trivial 0-byte stubs):
  `HLI = G_comp * (0.55 * HLI_Q + min(1.0, HLI_Q / 45.0) * (0.25 * HLI_P + 0.20 * HLI_E))`
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

UNVERIFIED_DEFAULT_LCU = 25.0


def sha256_source(source: str) -> str:
    """Compute canonical SHA-256 digest of normalized UTF-8 Python source."""
    norm = "\n".join(ln.rstrip() for ln in source.strip().splitlines())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def shannon_byte_entropy(data: bytes) -> float:
    """Compute Shannon entropy in bits/byte (`0..8`) to detect smuggled base64/binary weights."""
    if not data:
        return 0.0
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    n = float(len(data))
    return -sum((c / n) * math.log2(c / n) for c in counts if c > 0)


@dataclass
class LearningLedger:
    """Audited record of total resources consumed during the Heuristic Learning process."""

    task_name: str
    tier: str = "unverified"
    llm_tokens: int = 0
    mutation_rounds: int = 0
    id_eval_trials: int = 1
    ood_eval_trials: int = 0
    learn_wall_sec: float = 0.0
    solution_sha256: str = ""
    verified: bool = False

    @property
    def raw_lcu(self) -> float:
        return (self.llm_tokens / 4000.0) + (self.id_eval_trials / 8.0) + (self.learn_wall_sec / 15.0)

    @property
    def effective_lcu(self) -> float:
        if not self.verified and self.llm_tokens == 0 and self.mutation_rounds == 0:
            return max(UNVERIFIED_DEFAULT_LCU, self.raw_lcu)
        return max(0.05, self.raw_lcu)

    def audit_against_source(self, source: str) -> tuple[bool, list[str]]:
        violations: list[str] = []
        if self.ood_eval_trials > 0:
            violations.append(f"OOD leakage violation: {self.ood_eval_trials} OOD queries during learning (must be 0)")
        if self.id_eval_trials < 1:
            violations.append("Invalid ledger: `id_eval_trials` must be >= 1")
        if self.llm_tokens < 0 or self.learn_wall_sec < 0.0:
            violations.append("Invalid ledger: negative token or wall-time consumption")
        if self.verified and self.solution_sha256 and self.solution_sha256 != sha256_source(source):
            violations.append("Ledger SHA-256 mismatch: solution modified after learning audit")
        return (not violations), violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "tier": self.tier,
            "llm_tokens": self.llm_tokens,
            "mutation_rounds": self.mutation_rounds,
            "id_eval_trials": self.id_eval_trials,
            "ood_eval_trials": self.ood_eval_trials,
            "learn_wall_sec": round(self.learn_wall_sec, 3),
            "lcu": round(self.effective_lcu, 3),
            "solution_sha256": self.solution_sha256,
            "verified": self.verified,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], task_name: str = "") -> LearningLedger:
        return cls(
            task_name=str(d.get("task_name") or task_name),
            tier=str(d.get("tier", "custom")),
            llm_tokens=int(d.get("llm_tokens", 0)),
            mutation_rounds=int(d.get("mutation_rounds", 0)),
            id_eval_trials=int(d.get("id_eval_trials", 1)),
            ood_eval_trials=int(d.get("ood_eval_trials", 0)),
            learn_wall_sec=float(d.get("learn_wall_sec", 0.0)),
            solution_sha256=str(d.get("solution_sha256", "")),
            verified=bool(d.get("verified", False)),
        )


def load_ledger_for_solution(task_name: str, solution_path: Path) -> LearningLedger:
    """Discover per-file `<task>.ledger.json` or directory `_ledger.json` if present."""
    sidecar = solution_path.with_suffix(".ledger.json")
    if sidecar.exists():
        return LearningLedger.from_dict(json.loads(sidecar.read_text(encoding="utf-8")), task_name)
    dir_ledger = solution_path.parent / "_ledger.json"
    if dir_ledger.exists():
        all_d = json.loads(dir_ledger.read_text(encoding="utf-8"))
        if task_name in all_d:
            return LearningLedger.from_dict(all_d[task_name], task_name)
    return LearningLedger(task_name=task_name, verified=False)


@dataclass
class HLIBreakdown:
    """Full 3-Axis + Compliance breakdown of the Heuristic Learning Index (HLI)."""

    compliant: bool
    violations: list[str] = field(default_factory=list)
    hli: float = 0.0
    hli_q: float = 0.0
    hli_p: float = 0.0
    hli_e: float = 0.0
    capability_gate: float = 0.0
    duel_ratio_vs_nn: float = 0.0
    lcu: float = UNVERIFIED_DEFAULT_LCU
    nn_ref_unconstrained: float = 0.0
    hli_margin_vs_nn_ref: float = 0.0
    grade: str = "FAIL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "compliant": self.compliant,
            "violations": self.violations,
            "hli": round(self.hli, 2),
            "hli_q": round(self.hli_q, 2),
            "hli_p": round(self.hli_p, 2),
            "hli_e": round(self.hli_e, 2),
            "capability_gate": round(self.capability_gate, 3),
            "duel_ratio_vs_nn": round(self.duel_ratio_vs_nn, 3),
            "lcu": round(self.lcu, 3),
            "nn_ref_unconstrained": round(self.nn_ref_unconstrained, 2),
            "hli_margin_vs_nn_ref": round(self.hli_margin_vs_nn_ref, 2),
            "grade": self.grade,
        }


def _grade_for_hli(hli: float, compliant: bool) -> str:
    if not compliant:
        return "FAIL"
    if hli >= 88.0:
        return "SS"
    if hli >= 78.0:
        return "S"
    if hli >= 68.0:
        return "A"
    if hli >= 55.0:
        return "B"
    if hli >= 40.0:
        return "C"
    return "D"


def compute_parsimony_score(code_bytes: int, zlib_bytes: int, ast_nodes: int) -> float:
    """Axis 2 (`HLI-P`): MDL parsimony across executable bytes, zlib-compressed bytes, and AST nodes."""
    b_term = 0.14 * max(0.0, math.log(max(code_bytes, 1) / 1500.0))
    z_term = 0.12 * max(0.0, math.log(max(zlib_bytes, 1) / 750.0))
    a_term = 0.10 * max(0.0, math.log(max(ast_nodes, 1) / 380.0))
    return float(100.0 * math.exp(-(b_term + z_term + a_term)))


def compute_economy_score(lcu: float) -> float:
    """Axis 3 (`HLI-E`): Smooth Hill/Pareto learning-process economy over Learning Cost Units (`LCU`)."""
    return float(100.0 / (1.0 + (max(0.0, lcu) / 25.0) ** 0.75))


def compute_hli(
    *,
    integrity_passed: bool,
    integrity_violations: list[str],
    source: str,
    code_bytes: int,
    zlib_bytes: int,
    ast_nodes: int,
    id_score: float,
    ood_score: float | None,
    speed_score: float,
    nn_opponent: dict[str, Any],
    ledger: LearningLedger,
) -> HLIBreakdown:
    """Compute the unified Heuristic Learning Index (`HLI`) from quality, program size, and learning cost."""
    ledger_ok, ledger_viols = ledger.audit_against_source(source)
    compliant = bool(integrity_passed and ledger_ok)
    all_viols = [*integrity_violations, *ledger_viols]

    eff_ood = id_score if ood_score is None else ood_score
    q_task = 0.35 * id_score + 0.65 * eff_ood
    nn_id = float(nn_opponent.get("id_score", 50.0))
    nn_ood = float(nn_opponent.get("ood_score", 50.0))
    q_nn = max(10.0, 0.35 * nn_id + 0.65 * nn_ood)
    rho_nn = q_task / q_nn

    # Axis 1 (55%): Final Effectiveness HLI-Q in [0, 100]
    hli_q = float(min(100.0, max(0.0, 0.75 * q_task + 18.0 * min(rho_nn / 1.25, 1.1111) + 0.05 * speed_score)))
    # Axis 2 (25%): Program Size & Code Parsimony HLI-P in [0, 100]
    hli_p = compute_parsimony_score(code_bytes, zlib_bytes, ast_nodes)
    # Axis 3 (20%): Learning Process Total Economy HLI-E in [0, 100]
    lcu = ledger.effective_lcu
    hli_e = compute_economy_score(lcu)

    cap_gate = min(1.0, hli_q / 45.0)
    raw_hli = 0.55 * hli_q + cap_gate * (0.25 * hli_p + 0.20 * hli_e)
    final_hli = raw_hli if compliant else 0.0

    # Reference unconstrained Neural-Net HLI equivalent (if 0-NN rule were waived: float32 weights + H200 training LCU)
    nn_bytes = int(nn_opponent.get("weight_bytes", 400000))
    nn_q = float(min(100.0, max(0.0, 0.75 * q_nn + 18.0 * (1.0 / 1.25) + 5.0)))
    nn_p = compute_parsimony_score(nn_bytes, int(nn_bytes * 0.88), int(nn_bytes // 16))
    nn_lcu = max(45.0, float(nn_opponent.get("params", 100000)) / 2200.0)
    nn_e = compute_economy_score(nn_lcu)
    nn_ref = 0.55 * nn_q + min(1.0, nn_q / 45.0) * (0.25 * nn_p + 0.20 * nn_e)

    return HLIBreakdown(
        compliant=compliant,
        violations=all_viols,
        hli=final_hli,
        hli_q=hli_q,
        hli_p=hli_p,
        hli_e=hli_e,
        capability_gate=cap_gate,
        duel_ratio_vs_nn=rho_nn,
        lcu=lcu,
        nn_ref_unconstrained=nn_ref,
        hli_margin_vs_nn_ref=final_hli - nn_ref,
        grade=_grade_for_hli(final_hli, compliant),
    )


def run_audited_learning_session(
    task_name: str,
    solution_path: str | Path,
    *,
    tier: str = "audited_learn",
    llm_tokens: int = 4500,
    mutation_rounds: int = 2,
    autotune_rounds: int = 1,
    write_ledger: bool = True,
) -> dict[str, Any]:
    """Execute an ID-only audited Heuristic Learning loop (Diagnose -> AutoTune -> SHA-256 Ledger -> HLI Eval)."""
    from nanoheuristic.eval import evaluate_solution
    from nanoheuristic.opt import autotune_params, format_failure_slice

    p = Path(solution_path)
    t0 = time.perf_counter()
    # Step 1: ID-only FailureSlicer diagnostic (1 ID trial, 0 OOD trials!)
    init_id_rep = evaluate_solution(task_name, p, include_ood=False).to_dict()
    diag_brief = format_failure_slice(task_name, init_id_rep, with_kit=True)
    id_trials = 1

    # Step 2: ID-only Derivative-Free AutoTuner (0 OOD trials!)
    tune_res: dict[str, Any] = {"tuned": False, "eval_calls": 0}
    if autotune_rounds > 0 and init_id_rep["integrity"]["passed"] and not init_id_rep["error"]:
        tune_res = autotune_params(task_name, p, max_rounds=autotune_rounds, write_back=True)
        id_trials += int(tune_res.get("eval_calls", 0))

    wall_s = time.perf_counter() - t0
    final_src = p.read_text(encoding="utf-8")
    ledger = LearningLedger(
        task_name=task_name,
        tier=tier,
        llm_tokens=llm_tokens,
        mutation_rounds=mutation_rounds,
        id_eval_trials=id_trials,
        ood_eval_trials=0,
        learn_wall_sec=wall_s,
        solution_sha256=sha256_source(final_src),
        verified=True,
    )
    if write_ledger:
        p.with_suffix(".ledger.json").write_text(json.dumps(ledger.to_dict(), indent=2), encoding="utf-8")

    # Step 3: Frozen One-Shot Blind-OOD & HLI Evaluation
    final_rep = evaluate_solution(task_name, p, include_ood=True, ledger=ledger).to_dict()
    return {
        "task_name": task_name,
        "diagnostic_preview": diag_brief.splitlines()[:5],
        "autotune": tune_res,
        "ledger": ledger.to_dict(),
        "hli": final_rep["hli"],
        "id_score": final_rep["id_score"],
        "ood_score": final_rep["ood_score"],
        "ood_vs_nn": final_rep["ood_vs_nn"],
    }
