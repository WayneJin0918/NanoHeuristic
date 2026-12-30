"""Thin CLI dispatcher for NanoHeuristic."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nanoheuristic.eval import evaluate_solution, evaluate_suite, verify_submission
from nanoheuristic.opt import autotune_params, format_failure_slice
from nanoheuristic.tasks import TASK_REGISTRY


def main() -> None:
    parser = argparse.ArgumentParser(prog="nanoheuristic", description="NanoHeuristic CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    tasks = list(TASK_REGISTRY)

    p_ev = sub.add_parser("eval", help="Evaluate a single heuristic solution")
    p_ev.add_argument("--task", required=True, choices=tasks)
    p_ev.add_argument("--solution", required=True)
    p_ev.add_argument("--id-only", action="store_true")
    p_ev.add_argument("--json", action="store_true")

    p_dg = sub.add_parser("diagnose", help="Run FailureSlicer diagnostic on ID split")
    p_dg.add_argument("--task", required=True, choices=tasks)
    p_dg.add_argument("--solution", required=True)
    p_dg.add_argument("--with-kit", action="store_true")

    p_tu = sub.add_parser("autotune", help="Derivative-free AutoTuner on PARAMS (ID split only)")
    p_tu.add_argument("--task", required=True, choices=tasks)
    p_tu.add_argument("--solution", required=True)
    p_tu.add_argument("--rounds", type=int, default=2)
    p_tu.add_argument("--dry-run", action="store_true")

    p_su = sub.add_parser("suite", help="Evaluate tasks in a solution directory")
    p_su.add_argument("--dir", required=True)
    p_su.add_argument("--tier", default="")
    p_su.add_argument("--track", default="all", choices=["all", "dex", "classic"])
    p_su.add_argument("--id-only", action="store_true")
    p_su.add_argument("--out", default="")

    p_vr = sub.add_parser("verify-submission", help="Verify a benchmark JSON submission")
    p_vr.add_argument("json_path")

    p_rd = sub.add_parser("render", help="Render 3D MuJoCo ShadowHand MP4/GIF rollout")
    p_rd.add_argument("--task", required=True, choices=[k for k, t in TASK_REGISTRY.items() if t.track == "dex"])
    p_rd.add_argument("--solution", required=True)
    p_rd.add_argument("--compare", default="", help="Optional second solution for side-by-side MP4")
    p_rd.add_argument("--seed", type=int, default=100)
    p_rd.add_argument("--ood", action="store_true")
    p_rd.add_argument("--out", required=True)

    args = parser.parse_args()

    if args.cmd == "eval":
        d = evaluate_solution(args.task, args.solution, include_ood=not args.id_only).to_dict()
        if args.json:
            print(json.dumps(d, indent=2, ensure_ascii=False))
        else:
            ok = d["integrity"]["passed"]
            print(f"[{d['task_name']} · {d['track']}] {d['solution_path']} | Integrity={'PASS' if ok else 'FAIL'} (SLOC={d['integrity']['sloc']}, Parsimony={d['parsimony_score']})")
            if not ok or d["error"]:
                print(f"  Failure: {d['integrity']['violations'] or d['error']}")
                sys.exit(1)
            ood_str = "" if args.id_only else f" | OOD={d['ood_score']:.2f} ({d['ood_latency_ms']:.3f} ms, Gap={d['gen_gap']:+.2f})"
            print(f"  ID={d['id_score']:.2f} ({d['id_latency_ms']:.3f} ms){ood_str} | Speed={d['speed_score']:.1f} | NH={d['nh_score']:.2f}")
        sys.exit(0 if d["integrity"]["passed"] and not d["error"] else 1)

    if args.cmd == "diagnose":
        rep = evaluate_solution(args.task, args.solution, include_ood=False).to_dict()
        print(format_failure_slice(args.task, rep, with_kit=args.with_kit))
    elif args.cmd == "autotune":
        res = autotune_params(args.task, args.solution, max_rounds=args.rounds, write_back=not args.dry_run)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "suite":
        res = evaluate_suite(args.dir, tier=args.tier, track=args.track, include_ood=not args.id_only)
        for name, d in res["tasks"].items():
            print(f"{d['track']:7s} | {name:21s} | ID={d['id_score']:6.2f} | OOD={d['ood_score']:6.2f} | Gap={d['gen_gap']:+6.2f} | SLOC={d['integrity']['sloc']:3d} | NH={d['nh_score']:6.2f}")
        print("-" * 92)
        for trk in ("dex", "classic"):
            ts = res["track_summaries"][trk]
            if ts["mean_sloc"] > 0:
                print(f"TRACK   [{trk:7s}]               | ID={ts['mean_id']:6.2f} | OOD={ts['mean_ood']:6.2f} | Gap={ts['mean_gen_gap']:+6.2f} | SLOC={ts['mean_sloc']:4.1f} | NH={ts['mean_nh']:6.2f}")
        s = res["summary"]
        print(f"OVERALL [{res['tier']:21s}] | ID={s['mean_id']:6.2f} | OOD={s['mean_ood']:6.2f} | Gap={s['mean_gen_gap']:+6.2f} | SLOC={s['mean_sloc']:4.1f} | NH={s['mean_nh']:6.2f}")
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
            render_side_by_side,
            rollout_3d_frames,
            save_gif,
            save_mp4,
        )

        if args.compare:
            p = render_side_by_side(args.task, args.compare, args.solution, args.out, seed=args.seed, ood=args.ood)
            print(f"Saved side-by-side 3D MP4 -> {p}")
        else:
            frames = rollout_3d_frames(args.task, args.solution, seed=args.seed, ood=args.ood)
            if args.out.endswith(".gif"):
                save_gif(frames, args.out)
            else:
                save_mp4(frames, args.out)
            print(f"Saved 3D render ({len(frames)} frames) -> {args.out}")


if __name__ == "__main__":
    main()
