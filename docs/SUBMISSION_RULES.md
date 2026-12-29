# MiniHeuristic Submission & Verification Rules (社区提交与核验规范)

> [!IMPORTANT]
> **The Golden Rule of Heuristic Learning Evaluation:**
> All submitted policies MUST be optimized **strictly on the ID split (`--id-only`)**. Any submission that inspects, tunes on, or branches on OOD seeds/parameters is disqualified.

## 1. The 5-Pillar `H-Eval` Lock

Every official leaderboard entry is evaluated by `miniheuristic suite` across all 4 tasks and scored by:

$$\text{MH-Score} = 0.35 \cdot \text{ID} + 0.45 \cdot \text{OOD} + 0.10 \cdot \text{Speed} + 0.10 \cdot \text{Parsimony}$$

gated by **`IntegrityGuard == PASS`**:
1. **Zero Neural Nets**: No `torch`, `tensorflow`, `keras`, `jax`, `sklearn.neural_network`, `timm`, `transformers`, or GBDT frameworks (`xgboost`, `lightgbm`, `catboost`).
2. **Zero Gradient Descent**: No `.backward()`, `.grad`, autograd, or SGD loops — closed-form linear algebra (e.g. Ridge `(X^T X + λI)^-1 X^T Y`, SVD, PCA) and derivative-free search (coordinate search, Nelder-Mead, MCTS, alpha-beta, A*) are encouraged.
3. **Zero Runtime LLM / Network / I/O**: No `requests`, `urllib`, `openai`, `subprocess`, `open()`, `eval()`, `exec()`.
4. **Anti-Lookup-Table Lock**: No literal containers exceeding 2,000 elements.
5. **Parsimony Lock**: Compact, readable algorithms (`<= 120 SLOC` earns 100% parsimony; smooth decay above 120 SLOC).

## 2. Required PR Artifacts

1. **Solution files** under `miniheuristic/solutions/<your_handle_or_method>/<task>.py`.
2. **Trajectory log** (`benchmarks/<your_method>_trajectory.json`) disclosing:
   - Generator model (e.g. `Qwen2.5-Coder-7B`, `Gemini Flash-Lite`, `Claude`, `Human`, etc.)
   - Optimization scaffold used (`Raw`, `MiniHeuristic Harness`, `Custom Evolutionary`, etc.)
   - Number of ID-only iterations & wall-clock / token budget.
3. **Verified H-Eval JSON** produced by:
   ```bash
   miniheuristic suite --dir miniheuristic/solutions/<your_dir> --tier <your_tier> --out benchmarks/<version>_<your_tier>.json
   miniheuristic verify-submission benchmarks/<version>_<your_tier>.json
   ```
4. **Honest Failure Analysis**: 3–5 bullet points in the PR description explaining where your heuristic still drops on OOD or fails on edge cases.
