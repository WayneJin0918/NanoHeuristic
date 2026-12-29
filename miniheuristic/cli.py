"""CLI entrypoint for MiniHeuristic."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from miniheuristic.eval.harness import evaluate_solution
from miniheuristic.opt.harness_opt import HEURISTIC_KIT, autotune_params_on_id, format_failure_slice
from miniheuristic.tasks import TASK_REGISTRY


def cmd_eval(args: argparse.Namespace) -> int:
    report = evaluate_solution(args.task, args.solution, include_ood=not args.id_only)
    d = report.to_dict()
    if args.json:
        print(json.dumps(d, indent=2, ensure_ascii=False))
    else:
        print(f"[{d['task_name']}] {d['solution_path']}")
        print(f"  Integrity : {'PASS' if d['integrity']['passed'] else 'FAIL'} (SLOC={d['integrity']['sloc']}, Parsimony={d['parsimony_score']})")
        if not d["integrity"]["passed"]:
            print(f"  Violations: {d['integrity']['violations']}")
            return 1
        if d["error"]:
            print(f"  Error     : {d['error']}")
            return 1
        print(f"  ID Score  : {d['id_score']:.2f} (lat={d['id_latency_ms']:.3f} ms)")
        if not args.id_only:
            print(f"  OOD Score : {d['ood_score']:.2f} (lat={d['ood_latency_ms']:.3f} ms) | GenGap={d['gen_gap']:+.2f}")
        print(f"  Speed     : {d['speed_score']:.1f} | MH-Score: {d['mh_score']:.2f}")
    return 0 if d["integrity"]["passed"] and not d["error"] else 1


def cmd_diagnose(args: argparse.Namespace) -> int:
    report = evaluate_solution(args.task, args.solution, include_ood=False)
    print(format_failure_slice(args.task, report.to_dict()))
    if args.with_kit:
        print("\n" + HEURISTIC_KIT[args.task])
    return 0


def cmd_autotune(args: argparse.Namespace) -> int:
    res = autotune_params_on_id(
        args.task, args.solution, max_rounds=args.rounds, write_back=not args.dry_run
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_suite(args: argparse.Namespace) -> int:
    sol_dir = Path(args.dir)
    results: dict[str, Any] = {"tier": args.tier or sol_dir.name, "tasks": {}}
    mh_scores = []
    id_scores = []
    ood_scores = []

    for task_name in TASK_REGISTRY:
        sol_path = sol_dir / f"{task_name}.py"
        if not sol_path.exists():
            print(f"WARNING: missing {sol_path}", file=sys.stderr)
            continue
        rep = evaluate_solution(task_name, sol_path, include_ood=not args.id_only)
        d = rep.to_dict()
        results["tasks"][task_name] = d
        mh_scores.append(d["mh_score"])
        id_scores.append(d["id_score"])
        if not args.id_only:
            ood_scores.append(d["ood_score"])
        print(
            f"{task_name:18s} | ID={d['id_score']:6.2f} | OOD={d['ood_score']:6.2f} | "
            f"Gap={d['gen_gap']:+6.2f} | SLOC={d['integrity']['sloc']:3d} | MH={d['mh_score']:6.2f}"
        )

    results["summary"] = {
        "mean_id": round(sum(id_scores) / max(len(id_scores), 1), 3),
        "mean_ood": round(sum(ood_scores) / max(len(ood_scores), 1), 3) if ood_scores else 0.0,
        "mean_mh": round(sum(mh_scores) / max(len(mh_scores), 1), 3),
        "mean_gen_gap": round(
            (sum(id_scores) - sum(ood_scores)) / max(len(ood_scores), 1), 3
        ) if ood_scores else 0.0,
    }
    print("-" * 78)
    s = results["summary"]
    print(f"SUMMARY [{results['tier']}] | Mean ID={s['mean_id']:.2f} | Mean OOD={s['mean_ood']:.2f} | Mean Gap={s['mean_gen_gap']:+.2f} | Mean MH={s['mean_mh']:.2f}")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report -> {out_p}")
    return 0


def cmd_verify_submission(args: argparse.Namespace) -> int:
    p = Path(args.json_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    required_top = {"tier", "tasks", "summary"}
    missing = required_top - set(data.keys())
    if missing:
        print(f"FAIL: missing top-level keys {missing}")
        return 1
    for tname in TASK_REGISTRY:
        if tname not in data["tasks"]:
            print(f"FAIL: missing task `{tname}`")
            return 1
        t = data["tasks"][tname]
        if not t.get("integrity", {}).get("passed", False):
            print(f"FAIL: task `{tname}` failed IntegrityGuard: {t.get('integrity', {}).get('violations')}")
            return 1
    print(f"PASS: `{p}` is a valid MiniHeuristic submission (Mean MH-Score = {data['summary']['mean_mh']:.2f}).")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="miniheuristic", description="MiniHeuristic CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate a single heuristic solution")
    p_eval.add_argument("--task", required=True, choices=list(TASK_REGISTRY.keys()))
    p_eval.add_argument("--solution", required=True)
    p_eval.add_argument("--id-only", action="store_true", help="Evaluate ID split only (for optimization loops)")
    p_eval.add_argument("--json", action="store_true")
    p_eval.set_defaults(func=cmd_eval)

    p_diag = sub.add_parser("diagnose", help="Run FailureSlicer diagnostic on ID split")
    p_diag.add_argument("--task", required=True, choices=list(TASK_REGISTRY.keys()))
    p_diag.add_argument("--solution", required=True)
    p_diag.add_argument("--with-kit", action="store_true", help="Also print HeuristicKit primitives")
    p_diag.set_defaults(func=cmd_diagnose)

    p_tune = sub.add_parser("autotune", help="Derivative-free AutoTuner on PARAMS (ID split only)")
    p_tune.add_argument("--task", required=True, choices=list(TASK_REGISTRY.keys()))
    p_tune.add_argument("--solution", required=True)
    p_tune.add_argument("--rounds", type=int, default=2)
    p_tune.add_argument("--dry-run", action="store_true")
    p_tune.set_defaults(func=cmd_autotune)

    p_suite = sub.add_parser("suite", help="Evaluate all 4 tasks in a solution directory")
    p_suite.add_argument("--dir", required=True)
    p_suite.add_argument("--tier", default="")
    p_suite.add_argument("--id-only", action="store_true")
    p_suite.add_argument("--out", default="")
    p_suite.set_defaults(func=cmd_suite)

    p_ver = sub.add_parser("verify-submission", help="Verify a community benchmark JSON submission")
    p_ver.add_argument("json_path")
    p_ver.set_defaults(func=cmd_verify_submission)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
