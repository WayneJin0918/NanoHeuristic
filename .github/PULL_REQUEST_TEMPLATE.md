## Summary
Describe the heuristic solution, small-model optimizer, or diagnostic task added in this PR.

## H-Eval Verification
- [ ] Strictly ID-only optimization (no OOD leakage)
- [ ] `IntegrityGuard == PASS` across all submitted tasks
- [ ] `miniheuristic verify-submission` passes
- [ ] `ruff check` and `pytest -v` pass

## Honest Limitations & OOD Notes
Briefly note any remaining OOD generalization gap, latency tradeoff, or failure mode.
