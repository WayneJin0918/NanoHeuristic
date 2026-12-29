<div align="center">

<h1>MiniHeuristic</h1>
<h3>Principled Evaluation, Optimization &amp; Small-Model Empowerment for Heuristic Learning</h3>

<p>
  <a href="index.html"><img src="https://img.shields.io/badge/Blog%20%26%20Demo-Interactive-1A73E8?style=flat-square" alt="Blog & Demo" /></a>
  <a href="docs/REFLECTIONS.md"><img src="https://img.shields.io/badge/Findings-5%20Tiers%20×%204%20Domains-1F9D55?style=flat-square" alt="Findings" /></a>
  <a href="docs/SUBMISSION_RULES.md"><img src="https://img.shields.io/badge/H--Eval-ID%20%2B%20Blind%20OOD%20%2B%20AST%20Lock-6F42C1?style=flat-square" alt="H-Eval" /></a>
  <a href="docs/ROADMAP.md"><img src="https://img.shields.io/badge/Community-Open%20Challenges-C96442?style=flat-square" alt="Roadmap" /></a>
  <a href="README_ZH.md"><img src="https://img.shields.io/badge/文档-中文-1A73E8?style=flat-square" alt="中文文档" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-202124?style=flat-square" alt="License" /></a>
</p>

<p>
  <a href="#quick-start-30s-on-cpu">Quick Start (30s)</a> ·
  <a href="#main-results-oracle-vs-small-model-ladder">Main Results</a> ·
  <a href="#the-5-pillar-h-eval-protocol">H-Eval Protocol</a> ·
  <a href="#small-model-hl-harness">Small-Model Harness</a> ·
  <a href="docs/REFLECTIONS.md">Empirical Reflections</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

</div>

---

## Why MiniHeuristic?

Inspired by **Jiayi Weng (`@trinkle23897`)**, [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/), where frontier coding agents write pure-code, zero-neural-net, zero-gradient-descent policies that beat AlexNet on ImageNet and Deep RL on Atari/MuJoCo — **MiniHeuristic** investigates the three foundational questions that follow:

1. **How should Heuristic Learning (HL) be evaluated?**
   Raw dev-set score is easily Goodharted by color shortcuts, dev-seed overfitting, or giant lookup tables. We build **`H-Eval`**: a 5-pillar CPU-fast (<5s) evaluation harness weighting **Blind OOD Generalization (45%) > ID Dev (35%)**, gated by an AST **`IntegrityGuard`** (zero NN, zero GD, zero runtime LLM/I/O, anti-lookup-table) plus **Speed (10%)** and **Parsimony/SLOC (10%)**.
2. **How should Heuristic Learning be optimized?**
   We compare scalar feedback, prose-hint diagnostics (`Harness v1`), and **Structure-Parameter Separation (`Harness v2`: Verified Primitive Library + Derivative-Free `AutoTuner`)** against a highest-tier **Oracle (`Gemini Neon XHigh`)** — strictly locked to `--id-only`.
3. **How can Small Models approach Frontier Oracle HL quality?**
   We uncover the **Prose-Hint Paradox** (prose hints *hurt* `Flash-Lite`: `36.87 → 32.65` MH-Score due to implementation bugs) and show that **Verified Algorithmic Primitives + Derivative-Free `AutoTuner`** close **84.2%** of the gap (`36.87 → 80.88` vs Oracle `90.35`), while exposing the remaining **+17.5 OOD gap** where frontier models invent runtime adaptation (Online RLS, factorized kernel ridge, multi-hop relay beam search).

---

## Main Results: Oracle vs Small-Model Ladder

All tiers strictly optimized on **ID-only** (`--id-only`), then evaluated blindly on **OOD distribution shifts** (+25% pole mass/wind/2× noise, broken color shortcuts + unseen rotations, stronger 2-ply Hex opponent with perturbed openings, larger 18×18 tight-battery fog-of-war logistics maps):

| Tier | Generator & Scaffold | Mean ID | **Blind OOD** | GenGap | Avg SLOC | **Mean MH-Score** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`baseline_naive`** | Hand-written starter (`v01`) | 18.57 | 8.82 | +9.75 | 20.8 | **30.47** |
| **`small_raw`** | `Flash-Lite` scalar ID only (`v02`) | 30.63 | 13.66 | +16.97 | 36.5 | **36.87** |
| **`small_harness_v1`** | `Flash-Lite` + Prose Hints (`v03`) | 22.37 | 11.24 | +11.13 | 63.8 | **32.65** |
| **`small_harness_v2`** | **Verified Primitives + `AutoTuner` (`v05`)** | **91.26** | **66.14** | **+25.12** | **41.0** | **80.88** |
| **`oracle_xhigh`** | **`Gemini Neon (XHigh)` Oracle (`v04`)** | **95.57** | **83.64** | **+11.93** | **114.5** | **90.35** |

| Task (Domain) | `Naive` | `Small-Raw` | `Small-v1` | **`Small-v2`** | **`Oracle (XHigh)`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `control_pendulum` (Continuous Control) | 20.92 | 20.90 | 21.02 | **80.99** | **91.15** |
| `vision_shapetex` (Non-Neural Vision) | 52.77 | 54.46 | 50.01 | **79.82** | **89.48** |
| `game_hexgrid` (7×7 Adversarial Hex) | 20.00 | 20.00 | 30.16 | **90.51** | **97.75** |
| `plan_logistics` (Fog-of-War Routing) | 28.19 | 52.11 | 29.41 | **72.20** | **83.03** |

Full per-task diagnostics, trajectories, and reflections live in **[`docs/REFLECTIONS.md`](docs/REFLECTIONS.md)** and `benchmarks/*.json`.

---

## Quick Start (30s on CPU)

```bash
git clone https://github.com/WayneJin0918/MiniHeuristic.git
cd MiniHeuristic
pip install -e ".[dev]"

# Run the full 4-task H-Eval suite on Oracle or Small-Harness-v2 (<10s on CPU)
miniheuristic suite --dir miniheuristic/solutions/oracle --tier oracle_xhigh
miniheuristic suite --dir miniheuristic/solutions/small_harness_v2 --tier small_harness_v2

# Run ID-only FailureSlicer diagnostics + HeuristicKit
miniheuristic diagnose --task control_pendulum --solution miniheuristic/solutions/naive/control_pendulum.py --with-kit

# Run derivative-free AutoTuner on any policy exposing `PARAMS = {...}` (ID-only)
miniheuristic autotune --task control_pendulum --solution miniheuristic/solutions/small_harness_v2/control_pendulum.py --rounds 2

# Open the LatentLab-style Research Blog & Interactive Playground locally
python3 -m http.server 8000  # visit http://localhost:8000/index.html and /demo.html
```

---

## The 5-Pillar `H-Eval` Protocol

$$\text{MH-Score} = 0.35 \cdot \text{ID} + 0.45 \cdot \text{OOD} + 0.10 \cdot \text{Speed} + 0.10 \cdot \text{Parsimony}$$

1. **`IntegrityGuard` (AST Gate)**: Hard-disqualifies any neural network import (`torch`, `jax`, `keras`, `sklearn.neural_network`, GBDTs), gradient descent (`.backward()`, `.grad`), runtime LLM/network/file I/O, `eval`/`exec`, or lookup tables >2,000 elements.
2. **ID Dev Score (35%)**: The only split visible during optimization (`--id-only`).
3. **Blind OOD Score (45%)**: Hidden distribution shifts (physics/wind/noise, broken color shortcuts + rotation, stronger 2-ply opponent + perturbed openings, larger tight-battery maps).
4. **Speed Score (10%)**: Measured CPU `ms/step` or `ms/sample` against strict domain targets.
5. **Parsimony Score (10%)**: `100.0` for `SLOC <= 120`, smooth decay above 120 SLOC.

---

## Minimalist Architecture (`miniheuristic/`)

- `miniheuristic/eval.py`: Unified AST `IntegrityGuard`, 5-pillar `H-Eval` scorer, `evaluate_suite()`, and `verify_submission()`.
- `miniheuristic/opt.py`: `FailureSlicer` (structured error-mode diagnostics) and `AutoTuner` (derivative-free coordinate search on `PARAMS`, ID-only).
- `miniheuristic/primitives.py`: Compact, vectorized pure-NumPy/stdlib domain primitives (`swingup_energy_control`, `upright_lqr_control`, `extract_invariant_shape_texture`, `closed_form_rbf_ridge_fit`, `hex_resistance_score`, `grid_bfs_distances`).
- `miniheuristic/tasks/`: 4 self-contained `@register_task` downstream benchmarks — adding a new community task requires **only 1 file**.

---

## Community & Open Challenges

We are opening **MiniHeuristic** to collect community policies, small-model optimizers (7B–32B local models, MAP-Elites crossover, robust OOD-aware AutoTuners), and new "HL-Breaker" CPU tasks!
- Read [`CONTRIBUTING.md`](CONTRIBUTING.md) & [`docs/SUBMISSION_RULES.md`](docs/SUBMISSION_RULES.md)
- Browse open bounties in [`docs/ROADMAP.md`](docs/ROADMAP.md)
- Verify your submission with `miniheuristic verify-submission benchmarks/<your_run>.json`
