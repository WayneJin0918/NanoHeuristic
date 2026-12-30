---
name: Submit a NanoHeuristic Solution / Optimizer
about: Submit a verified pure-code heuristic or small-model optimizer to the NanoHeuristic leaderboard
labels: submission, leaderboard
---

### Submission Metadata
- **Handle / Team**:
- **Track**: `[ ] dex (Embodied & Dexterous)` / `[ ] classic` / `[ ] all (8 Tasks)`
- **Generator Model**: (e.g. `Qwen2.5-Coder-7B`, `Flash-Lite`, `Oracle`, `Human`)
- **Scaffold**: (e.g. `From 14-SLOC Nano Baseline`, `NanoHeuristic Primitives + AutoTuner`, `Custom`)
- **Iterations per Task (`--id-only`)**:

### Verification Checklist
- [ ] Strictly optimized on `--id-only` (zero OOD peeking)
- [ ] `nanoheuristic verify-submission benchmarks/<file>.json` passed
- [ ] `pytest -v tests/` passed
