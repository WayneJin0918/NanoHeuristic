# Contributing to NanoHeuristic

Welcome to **NanoHeuristic** — an ultra-minimalist, 100%-CPU open benchmark and optimization harness for **Heuristic Learning (HL)** across **Embodied & Dexterous Manipulation (`dex`)** and **Classic Cross-Domain AI (`classic`)**.

> **Foundational Credit:** NanoHeuristic is deeply inspired by and built in tribute to **Jiayi Weng (`@trinkle23897`)**:
> - Blog: [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) (Dec 2026) & *Learning Beyond Gradients*
> - GitHub Repository: [`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)

---

## Start Hacking the 14-Line Nano Baseline in 30 Seconds

We deliberately ship **`nanoheuristic/solutions/baseline/`** as an **ultra-concise ~14-SLOC average starter baseline** (`NH-Score ~38`) with huge headroom across all 8 tasks so anyone can copy it and climb the leaderboard:

```bash
cp -r nanoheuristic/solutions/baseline nanoheuristic/solutions/<your_handle>
nanoheuristic diagnose --task dex_inhand_rotate --solution nanoheuristic/solutions/<your_handle>/dex_inhand_rotate.py --with-kit
nanoheuristic eval --task dex_inhand_rotate --solution nanoheuristic/solutions/<your_handle>/dex_inhand_rotate.py --id-only
```

## 4 Ways to Contribute

1. **Climb the Leaderboard (`Track A: Pure-Code Policies`)**:
   - Beat `nano_baseline` (or challenge `oracle_xhigh`!) on `--track dex` (3-finger in-hand gaiting, tactile fragile grasp, non-prehensile Push-T, bimanual compliant peg-in-hole), `--track classic`, or `--track all`.
   - Must strictly optimize on `--id-only` and pass `IntegrityGuard` (zero neural nets, zero GD, zero I/O, no lookup tables >2,000 elements).
2. **Empower Small Models (`Track B: HL Optimizers & Primitive Libraries`)**:
   - Build better scaffolds (domain-randomized AutoTuners, MAP-Elites AST crossover, Oracle-to-Primitive distillation) so 7B–14B local models close the remaining blind-OOD gap to Frontier Oracles.
3. **Add 1-File Downstream Tasks (`Track C: New Embodied / HL-Breaker Tasks`)**:
   - Add a `<3s` pure-NumPy CPU task under `nanoheuristic/tasks/` with `@register_task` (e.g., dexterous pen spinning, cable routing, cloth folding, deformable grasp, signal decoding). Zero edits needed in `eval.py` or `opt.py`!
4. **Clean Negative Results (`First-Class Citizens`)**:
   - Rigorous demonstrations of where pure-code heuristics or `AutoTuner` overfit/fail are merged and credited alongside SOTA entries.

## Quick Pre-PR Check

```bash
pip install -e ".[dev]"
ruff check nanoheuristic/ tests/
pytest -v tests/
nanoheuristic suite --dir nanoheuristic/solutions/<your_handle> --tier <your_handle> --out benchmarks/<your_run>.json
nanoheuristic verify-submission benchmarks/<your_run>.json
```
