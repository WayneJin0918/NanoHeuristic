# Empirical Reflections on Heuristic Learning: Evaluation, Optimization, and the Small-Model Gap

> **Grounded in 5 controlled tiers × 4 downstream domains (`Control`, `Vision`, `Adversarial Game`, `Long-Horizon Planning`) under strict ID-only optimization and blind OOD evaluation.**

---

## 1. The Complete Empirical Picture

All five tiers below were evaluated by the exact same `H-Eval` harness (`miniheuristic suite`). Every optimizer (`Small-Raw`, `Small+Harness v1`, `Small+Harness v2`, `Oracle XHigh`) was **strictly locked to `--id-only`** — zero access to OOD seeds, zero access to OOD physics/lighting/opponent parameters.

| Tier | Generator & Scaffold | Mean ID | **Blind OOD** | GenGap (ID−OOD) | Avg SLOC | **Mean MH-Score** | Oracle Gap Closed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline_naive`** | Hand-written starter | 18.57 | 8.82 | +9.75 | 20.8 | **30.47** | 0.0% |
| **`small_raw`** | `Flash-Lite` (scalar ID only, 3 iters) | 30.63 | 13.66 | +16.97 | 36.5 | **36.87** | 10.7% |
| **`small_harness_v1`** | `Flash-Lite` + Prose Hints (`HeuristicKit`) | 22.37 | 11.24 | +11.13 | 63.8 | **32.65** | **−7.0%** |
| **`small_harness_v2`** | **Verified Primitives + `AutoTuner`** | **91.26** | **66.14** | **+25.12** | **41.0** | **80.88** | **84.2%** |
| **`oracle_xhigh`** | **`Gemini Neon (XHigh)` (ID-only)** | **95.57** | **83.64** | **+11.93** | **114.5** | **90.35** | **100.0%** |

### Per-Task Breakdown (`ID / Blind OOD / MH-Score`)

| Task | `Naive` | `Small-Raw` | `Small+Harness v1` | **`Small+Harness v2`** | **`Oracle (XHigh)`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`control_pendulum`** | 1.3 / 1.0 / **20.9** | 1.3 / 1.0 / **20.9** | 1.6 / 1.0 / **21.0** | 91.3 / 64.6 / **81.0** | **93.9 / 85.1 / 91.2** |
| **`vision_shapetex`** | 56.9 / 28.5 / **52.8** | 71.9 / 20.6 / **54.5** | 60.6 / 19.6 / **50.0** | 96.7 / 59.0 / **79.8** | **98.6 / 77.7 / 89.5** |
| **`game_hexgrid`** | 0.0 / 0.0 / **20.0** | 0.0 / 0.0 / **20.0** | 12.5 / 15.0 / **30.2** | 100.0 / 85.0 / **90.5** | **100.0 / 95.0 / 97.8** |
| **`plan_logistics`** | 16.0 / 5.7 / **28.2** | 49.3 / 33.0 / **52.1** | 14.9 / 9.4 / **29.4** | 77.1 / 56.0 / **72.2** | **89.8 / 76.8 / 83.0** |

---

## 2. Four Core Reflections on Heuristic Learning

### Reflection 1: Evaluating Heuristic Learning Without Blind OOD Shift Is Broken
Look at `vision_shapetex` for `small_raw`: it jumped from `56.94 → 71.94` on ID (+15 points over naive), **yet its blind OOD accuracy *dropped* from `28.54 → 20.62` (`GenGap = +51.32`)**! Why? Because it exploited raw RGB color statistics that correlate with labels on ID but shift on OOD.

Even more strikingly, compare `small_harness_v2` vs `oracle_xhigh`:
- On **ID alone**, they look almost tied: **`91.26` vs `95.57`** (only 4.3 points apart).
- On **blind OOD**, the gap explodes to **17.5 points (`66.14` vs `83.64`)**!
- **Lesson for HL Eval Design**: Any serious Heuristic Learning benchmark *must* pair:
  1. **Blind distribution-shifted OOD evaluation** weighted higher than ID (`0.45 OOD` vs `0.35 ID`),
  2. **AST `IntegrityGuard`** blocking neural nets, gradient descent, runtime LLM/network calls, and lookup-table memorization, and
  3. **Speed + Parsimony (`SLOC`)** gates so agents cannot brute-force latency or bloat code into unreadable spaghetti.

### Reflection 2: The "Prose-Hint Paradox" — Why Verbal Scaffolding Fails Small Models
Before running our experiments, we hypothesized that giving `Flash-Lite` `FailureSlicer` diagnostics + `HeuristicKit` prose hints (`Harness v1`) would help it climb toward Oracle. **The data proved us wrong (`36.87 → 32.65`, −4.22 MH-Score).**

Inspecting the generated code revealed why:
- Prose hints encouraged `Flash-Lite` to attempt sophisticated algorithms (energy-shaping, 0-1 Dijkstra, BFS + battery margin) from scratch, nearly doubling code length (`36.5 → 63.8` SLOC).
- In pure-code Heuristic Learning, **a single sign flip in pendulum energy shaping (`control_pendulum: 1.58`) or a single off-by-one wall check (`plan_logistics: 14.85`) yields near-zero reward** — there is no smooth gradient basin to rescue a buggy program!
- Furthermore, when given a long prompt describing an external library without pre-wired imports, `Flash-Lite` even defaulted back to rewriting buggy boilerplate from scratch.

### Reflection 3: Verified Primitives + Structure-Parameter Separation Closes 84.2% of the Gap
When we shifted from *prose hints* (`Harness v1`) to **executable, unit-tested, domain-general primitives (`miniheuristic.opt.primitives`) + derivative-free `AutoTuner` (`Harness v2`)**:
- `control_pendulum` jumped from `1.58 → 91.26` ID (`64.56` OOD) — `AutoTuner` alone added **+31.2 ID points (`60.05 → 91.26`)** in 49 CPU evals with zero gradient descent.
- `game_hexgrid` jumped from `12.50 → 100.00` ID and **`85.00%` blind OOD win rate** against the stronger 2-ply tactical opponent.
- Overall MH-Score leaped from **`32.65 → 80.88`**, closing **84.2%** of the gap between `Small-Raw` (`36.87`) and the `Gemini Neon (XHigh)` Oracle (`90.35`), in just **41 SLOC average**!

**Takeaway for Small-Model HL**: Don't ask small models to re-derive physics sign conventions, morphological masks, or Laplacian solvers from scratch on every task. **Distill Frontier Oracle discoveries into a compact, verified Primitive Library**, wire it into the coding template, and separate **algorithmic structure (LLM)** from **continuous constants (derivative-free `AutoTuner`)**.

### Reflection 4: The "AutoTuner Overfitting Trap" & What Frontier Models Uniquely Invent
Why did `Oracle (XHigh)` still beat `Small+Harness v2` by **+17.5 points on blind OOD** (`83.64` vs `66.14`)?
1. **AutoTuner overfits ID safety margins**: On `plan_logistics`, `AutoTuner` greedily shrank `safety_margin` from `3 → 1` to squeeze +11.6 points on 14×14 ID maps — which hurt survival on 18×18 OOD maps (`GenGap = +21.07`).
2. **Oracle invents *runtime adaptation & invariance***:
   - Instead of fixed tuned gains, Oracle wrote **Online 2×2 Recursive Least Squares (RLS) System Identification + Exact 4-Pole Ackermann Placement** on `control_pendulum` (`85.07` OOD vs `64.56`).
   - Instead of a single RBF kernel, Oracle invented **Factorized Product Kernel Ridge (`K = K_shape * K_tex + w*(K_shape + K_tex)`)** with verified `0.00000` drift under RGB permutation/inversion (`77.71` OOD vs `58.96`).
   - Instead of greedy single-step scheduling, Oracle built **DP-Pruned Event-Driven Beam Search with Multi-Hop Charger Relays** (`76.78` OOD vs `56.02`).

**Open Research Challenge for the Community**: How do we build **Domain-Randomized / Perturbed-ID `AutoTuner`** (to stop derivative-free tuning from shrinking safety margins) and **Oracle-to-Primitive Distillation Pipelines** that automatically turn frontier discoveries into reusable building blocks for 7B–14B local models? Join us in [`docs/ROADMAP.md`](ROADMAP.md)!
