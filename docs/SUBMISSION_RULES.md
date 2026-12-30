# NanoHeuristic Submission & Verification Rules (社区刷榜与复核规范)

> **Inspired by:** Jiayi Weng (`@trinkle23897`), [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ([`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)).

> [!IMPORTANT]
> **The Golden Rule of Heuristic Learning Evaluation:**
> All submitted policies MUST be developed and tuned **strictly on the ID split (`--id-only`)**. Any submission that inspects, tunes on, or branches on OOD seeds/physics is disqualified.

## 1. The 5-Pillar `H-Eval` Lock (`NH-Score`)

Every submission (`--track dex`, `--track classic`, or `--track all`) is scored by:

$$\text{NH-Score} = 0.35 \cdot \text{ID} + 0.45 \cdot \text{Blind\_OOD} + 0.10 \cdot \text{Speed} + 0.10 \cdot \text{Parsimony}$$

gated by **`IntegrityGuard == PASS`**:
1. **Zero Neural Nets**: No `torch`, `tensorflow`, `keras`, `jax`, `sklearn.neural_network`, `timm`, `transformers`, or GBDTs (`xgboost`, `lightgbm`, `catboost`).
2. **Zero Gradient Descent**: No `.backward()`, `.grad`, autograd, or SGD loops — closed-form linear algebra (Ridge, SVD, RLS) and derivative-free search (coordinate search, MCTS, alpha-beta, BFS/DP) are encouraged.
3. **Zero Runtime LLM / Network / I/O**: No `requests`, `urllib`, `openai`, `subprocess`, `open()`, `eval()`, `exec()`.
4. **Anti-Lookup-Table Lock**: No literal containers exceeding 2,000 elements.
5. **Nano Parsimony Lock**: Compact, readable algorithms (`<= 120 SLOC` earns `100.0` parsimony; smooth decay above 120 SLOC).

## 2. Required PR Artifacts

1. **Solution files** under `nanoheuristic/solutions/<your_handle>/<task>.py`.
2. **Provenance disclosure** in PR description or trajectory JSON: generator model (`Human`, `Qwen2.5-Coder-7B`, `Flash-Lite`, `Claude`, etc.), scaffold used, and ID-only iteration budget.
3. **Verified H-Eval JSON**:
   ```bash
   nanoheuristic suite --dir nanoheuristic/solutions/<your_handle> --tier <your_handle> --track all --out benchmarks/<version>_<your_handle>.json
   nanoheuristic verify-submission benchmarks/<version>_<your_handle>.json
   ```
