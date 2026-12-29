---
name: Submit a Heuristic Solution / Small-Model Optimizer
about: Submit a verified MiniHeuristic policy or optimization scaffold to the community leaderboard
labels: submission, leaderboard
---

### Submission Metadata
- **Handle / Team**:
- **Track**: `[ ] Track A (Policy)` / `[ ] Track B (Small-Model Optimizer)`
- **Generator Model**: (e.g. `Qwen2.5-Coder-7B`, `Flash-Lite`, `Oracle`, `Human`)
- **Optimization Scaffold**: (e.g. `Raw`, `MiniHeuristic Harness`, `Custom`)
- **Iterations per Task (ID-Only)**:

### Verification Checklist
- [ ] Strictly optimized on `--id-only` (zero OOD peeking)
- [ ] `miniheuristic verify-submission benchmarks/<file>.json` passed
- [ ] `pytest -v tests/` passed
- [ ] Attached trajectory JSON + H-Eval JSON

### Key Insights & Failure Modes
- What algorithmic structure mattered most?
- Where did ID vs OOD generalization gap appear?
