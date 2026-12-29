# Contributing to MiniHeuristic

Welcome to **MiniHeuristic** — an open, reproducible benchmark & optimization harness for studying **Heuristic Learning (HL)**: how to evaluate pure-code policies rigorously, how to optimize them without gradient descent, and how to empower **small models** to approach frontier-model Heuristic Learning quality.

Inspired by Jiayi Weng (`@trinkle23897`), [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/), and following the open-benchmark rigor of [`LatentLab`](https://github.com/WayneJin0918/LatentLab).

## 4 Ways to Contribute

1. **New Heuristic Solutions (`Track A: Policy Submissions`)**:
   - Beat our Oracle or Small-Model baselines on any of the 4 tasks (`control_pendulum`, `vision_shapetex`, `game_hexgrid`, `plan_logistics`) with pure Python + NumPy/SciPy code.
   - Must pass `IntegrityGuard` (zero neural nets, zero GD, zero runtime LLM/network calls, no lookup-table abuse).
2. **Small-Model HL Optimizers (`Track B: Harness & Scaffold Innovations`)**:
   - Propose a better optimization scaffold (e.g., MAP-Elites crossover, symbolic regression, evolutionary tree search, failure-slice summarizer, derivative-free CMA-ES tuner) that boosts `Flash-Lite` / `7B–14B` models closer to the Frontier Oracle under the same iteration budget.
3. **New "HL-Breaker" Downstream Tasks (`Track C: Diagnostic Tasks`)**:
   - Add a fast CPU (< 5s) downstream task with a principled **ID vs OOD shift** that exposes a new failure mode of Heuristic Learning (e.g., partial observability, non-stationary opponent adaptation, multi-modal perception, causal intervention).
4. **Clean Negative Results (`First-Class Citizens`)**:
   - Rigorous evidence of *where* pure-code heuristics fail, *where* small models cannot close the gap even with scaffolding, or *how* an eval metric gets Goodharted is merged and credited alongside SOTA entries.

## Quick Verification Before Opening a PR

```bash
pip install -e ".[dev]"
ruff check miniheuristic/ tests/
pytest -v tests/
miniheuristic suite --dir miniheuristic/solutions/<your_dir> --tier <your_tier> --out benchmarks/<your_run>.json
miniheuristic verify-submission benchmarks/<your_run>.json
```

See [`docs/SUBMISSION_RULES.md`](docs/SUBMISSION_RULES.md) for the mandatory provenance, ID-only optimization lock, and verification rules.
