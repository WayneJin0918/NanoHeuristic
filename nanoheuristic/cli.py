"""CLI for NanoHeuristic 2.0: Code-vs-Neural-Net Duels, Diagnostics, AutoTuning & 3D Rendering."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nanoheuristic.eval import evaluate_solution, evaluate_suite, verify_submission
from nanoheuristic.hli import run_audited_learning_session
from nanoheuristic.opt import autotune_params, format_failure_slice
from nanoheuristic.tasks import TASK_REGISTRY, TRACKS


def _fmt_bytes(b: int) -> str:
    return f"{b} B" if b < 1024 else (f"{b/1024:.1f} KB" if b < 1048576 else f"{b/1048576:.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(prog="nanoheuristic", description="NanoHeuristic 2.0: Beating Neural Nets with Code")
    sub = parser.add_subparsers(dest="cmd", required=True)
    tasks = list(TASK_REGISTRY)

    p_ev = sub.add_parser("eval", help="Duel a single pure-code heuristic against its Trained PyTorch Neural Network")
    p_ev.add_argument("--task", required=True, choices=tasks)
    p_ev.add_argument("--solution", required=True)
    p_ev.add_argument("--id-only", action="store_true")
    p_ev.add_argument("--json", action="store_true")

    p_dg = sub.add_parser("diagnose", help="Run FailureSlicer diagnostic on ID split (zero OOD leakage)")
    p_dg.add_argument("--task", required=True, choices=tasks)
    p_dg.add_argument("--solution", required=True)
    p_dg.add_argument("--with-kit", action="store_true")

    p_tu = sub.add_parser("autotune", help="Derivative-free AutoTuner on PARAMS (ID split only)")
    p_tu.add_argument("--task", required=True, choices=tasks)
    p_tu.add_argument("--solution", required=True)
    p_tu.add_argument("--rounds", type=int, default=2)
    p_tu.add_argument("--dry-run", action="store_true")

    p_su = sub.add_parser("suite", help="Evaluate a directory of pure-code solutions with full HLI & PyTorch NN Duels")
    p_su.add_argument("--dir", required=True)
    p_su.add_argument("--tier", default="")
    p_su.add_argument("--track", default="all", choices=["all", *TRACKS])
    p_su.add_argument("--id-only", action="store_true")
    p_su.add_argument("--out", default="")

    p_ln = sub.add_parser("learn", help="Run an audited ID-only Heuristic Learning loop & record verifiable LearningLedger")
    p_ln.add_argument("--task", required=True, choices=tasks)
    p_ln.add_argument("--solution", required=True)
    p_ln.add_argument("--tokens", type=int, default=4500, help="Declared/logged LLM synthesis tokens for this session")
    p_ln.add_argument("--rounds", type=int, default=2, help="Number of structural mutation rounds")
    p_ln.add_argument("--autotune-rounds", type=int, default=1)
    p_ln.add_argument("--no-write-ledger", action="store_true")

    p_vr = sub.add_parser("verify-submission", help="Verify a benchmark JSON submission")
    p_vr.add_argument("json_path")

    p_rd = sub.add_parser("render", help="Render 3D MuJoCo GPU rollout or Split-Screen Neural-Net vs Pure-Code Duel")
    p_rd.add_argument("--task", required=True, choices=[k for k, t in TASK_REGISTRY.items() if t.track == "robotics"])
    p_rd.add_argument("--solution", required=True)
    p_rd.add_argument("--vs-nn", action="store_true", help="Render split-screen against the real trained PyTorch Neural Policy!")
    p_rd.add_argument("--seed", type=int, default=1003)
    p_rd.add_argument("--ood", action="store_true")
    p_rd.add_argument("--out", required=True)

    args = parser.parse_args()

    if args.cmd == "eval":
        d = evaluate_solution(args.task, args.solution, include_ood=not args.id_only).to_dict()
        if args.json:
            print(json.dumps(d, indent=2, ensure_ascii=False))
        else:
            ok = d["integrity"]["passed"]
            cb = _fmt_bytes(d["integrity"]["code_bytes"])
            nn = d["nn_opponent"]
            print(f"[{d['task_name']} · {d['track']}] Code={cb} ({d['integrity']['sloc']}L) vs NN={_fmt_bytes(nn['weight_bytes'])} ({nn['params']:,} params, {d['compression_x']}x smaller)")
            if not ok or d["error"]:
                print(f"  Failure: {d['integrity']['violations'] or d['error']}")
                sys.exit(1)
            ood_str = "" if args.id_only else f" | OOD={d['ood_score']:.2f} vs NN {nn['ood_score']:.2f} ({d['ood_vs_nn']:+.2f})"
            verdict = "BEATS NN" if d["beats_nn_ood"] else "TRAILS NN"
            h = d["hli"]
            print(f"  ID={d['id_score']:.2f} vs NN {nn['id_score']:.2f} ({d['id_vs_nn']:+.2f}){ood_str} | [{verdict}]")
            print(f"  HLI={h['hli']:.2f} [{h['grade']}] (Q={h['hli_q']:.1f} | P={h['hli_p']:.1f} | E={h['hli_e']:.1f}, LCU={h['lcu']:.2f})")
        sys.exit(0 if d["integrity"]["passed"] and not d["error"] else 1)

    if args.cmd == "diagnose":
        rep = evaluate_solution(args.task, args.solution, include_ood=False).to_dict()
        print(format_failure_slice(args.task, rep, with_kit=args.with_kit))
    elif args.cmd == "autotune":
        res = autotune_params(args.task, args.solution, max_rounds=args.rounds, write_back=not args.dry_run)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "learn":
        res = run_audited_learning_session(
            args.task,
            args.solution,
            llm_tokens=args.tokens,
            mutation_rounds=args.rounds,
            autotune_rounds=args.autotune_rounds,
            write_ledger=not args.no_write_ledger,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "suite":
        res = evaluate_suite(args.dir, tier=args.tier, track=args.track, include_ood=not args.id_only)
        print(f"{'TRACK':9s} | {'ARENA':16s} | {'BYTES(ZLIB)':>12s} | {'CODE ID/OOD':>13s} | {'NN ID/OOD':>13s} | {'LCU':>5s} | {'HLI (Q/P/E)':>24s}")
        print("-" * 108)
        for name, d in res["tasks"].items():
            nn = d["nn_opponent"]
            cb = f"{_fmt_bytes(d['integrity']['code_bytes'])}({d['integrity']['zlib_bytes']}B)"
            h = d["hli"]
            print(
                f"{d['track']:9s} | {name:16s} | {cb:>12s} | "
                f"{d['id_score']:5.1f} / {d['ood_score']:5.1f} | "
                f"{nn['id_score']:5.1f} / {nn['ood_score']:5.1f} | "
                f"{h['lcu']:5.1f} | "
                f"{h['hli']:5.2f}[{h['grade']:>2s}] ({h['hli_q']:4.1f}/{h['hli_p']:4.1f}/{h['hli_e']:4.1f})"
            )
        print("-" * 108)
        s = res["summary"]
        print(
            f"OVERALL [{res['tier']:14s}] | {_fmt_bytes(s['mean_bytes']):>12s} | "
            f"{s['mean_id']:5.1f} / {s['mean_ood']:5.1f} | "
            f"{s['nn_mean_id']:5.1f} / {s['nn_mean_ood']:5.1f} | "
            f"{s['mean_lcu']:5.1f} | "
            f"HLI={s['mean_hli']:.2f} (Q={s['mean_hli_q']:.1f} P={s['mean_hli_p']:.1f} E={s['mean_hli_e']:.1f} | {s['nn_ood_wins']}/{s['total_tasks']} WINS, {s['compression_x']}x)"
        )
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Saved report -> {out_p}")
    elif args.cmd == "verify-submission":
        ok, msg = verify_submission(args.json_path)
        print(msg)
        sys.exit(0 if ok else 1)
    elif args.cmd == "render":
        from nanoheuristic.render3d import (
            render_nn_vs_code_duel,
            rollout_3d_frames,
            save_gif,
            save_mp4,
        )

        if args.vs_nn:
            p = render_nn_vs_code_duel(args.task, args.solution, args.out, seed=args.seed, ood=args.ood)
            print(f"Saved 3D Neural-Net vs Pure-Code Duel -> {p}")
        else:
            frames = rollout_3d_frames(args.task, solution_path=args.solution, seed=args.seed, ood=args.ood)
            (save_gif if args.out.endswith(".gif") else save_mp4)(frames, args.out)
            print(f"Saved 3D render ({len(frames)} frames) -> {args.out}")


if __name__ == "__main__":
    main()
