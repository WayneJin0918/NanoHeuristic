<div align="center">

<h1>NanoHeuristic</h1>
<h3>Ultra-Minimalist Benchmark, Evaluation &amp; Optimization Harness for Heuristic Learning<br/><sub>Embodied &amp; Dexterous Manipulation + Classic Cross-Domain AI · 100% Pure Code · Zero Neural Nets · Zero Gradients</sub></h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/Inspired%20by-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/Upstream%20Inspiration-Trinkle23897%2Fbeating--neural--nets-202124?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="index.html"><img src="https://img.shields.io/badge/Blog%20%26%20Dex%20Playground-Interactive-1A73E8?style=flat-square" alt="Blog & Demo" /></a>
  <a href="docs/REFLECTIONS.md"><img src="https://img.shields.io/badge/Suite-8%20Tasks%20(4%20Dex%20%2B%204%20Classic)-1F9D55?style=flat-square" alt="8 Tasks" /></a>
  <a href="docs/SUBMISSION_RULES.md"><img src="https://img.shields.io/badge/Nano%20Baseline-14.4%20Avg%20SLOC-C96442?style=flat-square" alt="14.4 Avg SLOC" /></a>
  <a href="README_ZH.md"><img src="https://img.shields.io/badge/文档-中文-1A73E8?style=flat-square" alt="中文文档" /></a>
</p>

<p>
  <a href="#credits--tribute-to-jiayi-weng">Credits to Jiayi Weng</a> ·
  <a href="#hack-the-14-line-nano-baseline-in-30s">30s Quick Start</a> ·
  <a href="#8-task-leaderboard-dexterous-hand--classic-hl">8-Task Leaderboard</a> ·
  <a href="#five-empirical-discoveries">5 Discoveries</a> ·
  <a href="CONTRIBUTING.md">Climb the Leaderboard</a>
</p>

</div>

---

## Credits &amp; Tribute to Jiayi Weng

**NanoHeuristic** is directly inspired by and built in tribute to **Jiayi Weng ([`@trinkle23897`](https://github.com/Trinkle23897))** and his landmark research on **Heuristic Learning (HL)**:

- **Foundational Essay**: [**Beating Neural Nets with Code**](https://trinkle23897.github.io/beating-neural-nets/) *(Dec 24, 2026)* &amp; earlier [*Learning Beyond Gradients (LBG)*](https://trinkle23897.github.io/)
- **Open-Source Repository**: [**`Trinkle23897/beating-neural-nets`**](https://github.com/Trinkle23897/beating-neural-nets)

In *Beating Neural Nets with Code*, Jiayi Weng demonstrated that when coding agents iteratively refine raw source code from execution feedback — with **zero neural networks, zero gradient descent, and zero runtime tokens** — pure code can match or beat deep learning across domains long assumed to require neural weights:
- **ImageNet-1K**: `66.0%` top-1 accuracy in `237` lines of Python (Fisher vectors + closed-form ridge + top-25 cross-class calibration), nearly **+10 points ahead of AlexNet (`56.5%`)**.
- **CIFAR-100**: `72.07%` in `1.62 MB` (no imports / no kernel ridge, beating ResNet-20's `69.06%`) and `79.66%` with stored exemplars.
- **Atari &amp; MuJoCo**: `413,929` on *Montezuma's Revenge* (up from `400` six months prior), `53/57` Atari wins over LBG, and `7/11` MuJoCo wins against neural SAC/TQC baselines.
- **19×19 Go**: ~`2,000` lines of C++ (pattern tables + MCTS self-play without neural nets) achieving `75.0%` (`384/512`) win rate against Pachi 500 and `+370` Elo over the model playing directly.

**Why NanoHeuristic?** Building on Jiayi Weng's insight (*"Code was the first form of artificial intelligence. I think it'll be the last, too"*), we create an ultra-minimalist, laptop-friendly (`<15s` pure-NumPy CPU) community benchmark &amp; playground focused on:
1. **Embodied &amp; Dexterous Manipulation (`dex` track)** + **Classic Cross-Domain HL (`classic` track)**;
2. **Ultra-concise `nano_baseline` (`14.4` average SLOC — `9.0` SLOC on Dexterous tasks!)** designed as a clean starting line for the community to hack and climb ("刷榜");
3. **Principled `H-Eval` (`Blind OOD 45% > ID 35%` + AST `IntegrityGuard` + Parsimony)** and **Small-Model Empowerment (`nanoheuristic.primitives` + gradient-free `AutoTuner`)**.

---

## 8-Task Leaderboard: Dexterous Hand + Classic HL

Every optimizer tier (`small_harness`, `oracle_xhigh`) was **strictly locked to `--id-only`** — zero access to OOD seeds or OOD physical shifts.

| Tier | Description | Dex OOD | Classic OOD | **Overall ID** | **Blind OOD** | Avg SLOC | **Overall NH-Score** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nano_baseline`** | **Ultra-minimalist starter (`v10`)** | 23.06 | 8.82 | 30.95 | **15.94** | **14.4** | **38.01** |
| **`small_harness`** | **Nano Primitives + `AutoTuner` (`v11`)** | **71.71** | 66.14 | 86.10 | **68.92** | **34.8** | **80.85** |
| **`oracle_xhigh`** | **`Gemini Neon (XHigh)` ID-Only (`v12`)** | 65.27 | **83.64** | **96.08** | **74.45** | 112.9 | **86.77** |

### Per-Task Breakdown (`ID / Blind OOD / NH-Score [SLOC]`)

| Track | Task | Domain &amp; OOD Shift | `nano_baseline` *(Starter)* | `small_harness` *(0-GD)* | `oracle_xhigh` *(ID-Only)* |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **`dex`** | `dex_inhand_rotate` | 3-Finger In-Hand Gaiting ($\mu=0.52$, eccentric CoM) | 12.1 / 5.3 / **26.6** `[6]` | **100 / 90.2 / 95.6** `[27]` | 100 / 83.1 / **92.4** `[112]` |
| **`dex`** | `dex_tactile_grasp` | Blind Tactile Slip/Crush Reflex (2.5× noise, tight crush) | 62.2 / 33.3 / **56.7** `[6]` | **100 / 83.2 / 92.5** `[30]` | 100 / *2.0* / *55.9* `[108]` |
| **`dex`** | `dex_pusht` | Contact-Rich Non-Prehensile Push-T ($\pm 165^\circ$ inverted) | 10.2 / 8.7 / **27.5** `[10]` | 31.2 / 22.1 / **40.9** `[23]` | **90.7 / 80.8 / 88.1** `[112]` |
| **`dex`** | `dex_bimanual_handover` | Dual-Arm Catch, Handover &amp; Chamfer Peg-in-Hole ($\pm 40\text{mm}$) | 88.9 / 45.0 / **71.4** `[14]` | 92.6 / 91.3 / **93.5** `[35]` | **95.8 / 95.2 / 96.3** `[113]` |
| **`classic`** | `control_pendulum` | Underactuated Swing-Up &amp; Tracking (+25% mass, wind) | 1.3 / 1.0 / **20.9** `[13]` | 91.3 / 64.6 / **81.0** `[40]` | **93.9 / 85.1 / 91.2** `[100]` |
| **`classic`** | `vision_shapetex` | Zero-NN 24×24 Vision (broken color shortcuts, rotation) | 56.9 / 28.5 / **52.8** `[14]` | 96.7 / 59.0 / **80.0** `[28]` | **98.6 / 77.7 / 89.5** `[118]` |
| **`classic`** | `game_hexgrid` | 7×7 Hex Adversarial Search (perturbed openings, 2-ply opp) | 0.0 / 0.0 / **20.0** `[18]` | 100 / 85.0 / **91.2** `[43]` | **100 / 95.0 / 97.8** `[120]` |
| **`classic`** | `plan_logistics` | Fog-of-War Battery Routing (18×18 denser tight-battery maps) | 16.0 / 5.7 / **28.2** `[34]` | 77.1 / 56.0 / **72.2** `[52]` | **89.8 / 76.8 / 83.1** `[120]` |

> **Wide-Open Community Leaderboard Headroom!** Even our `oracle_xhigh` (`86.77`) leaves **+6.5 NH-Score points on the table** because of its spectacular ID-overfitting collapse on `dex_tactile_grasp` (`100.0 ID → 2.0 OOD`, where our 30-line `small_harness` scored `92.5`!). Can you break **`93.0+` Overall NH-Score** in `<50` average SLOC?

---

## Five Empirical Discoveries

1. **112 Lines of Pure Code Solves Contact-Rich Push-T (`80.8` Blind OOD) &amp; Bimanual Peg-in-Hole (`95.2` Blind OOD)**: Without a single neural weight or demonstration trajectory, pure geometric contact mechanics (4-disk Lyapunov contact MPC + orbiting on Push-T; chamfer-force zero-crossing bisection + 1D cow-path search on Bimanual Peg-in-Hole) achieves sub-`0.09 ms` CPU control.
2. **Occam's Razor Beats Frontier Over-Engineering (`dex_tactile_grasp`: 30-SLOC Nano `92.5` vs 108-SLOC Oracle `55.9`)**: When optimizing strictly on ID (`noise=0.004`), the Frontier Oracle built an aggressive 2-point secant RLS estimator that scored **100.00/100 on ID** — and collapsed to **2.01/100 on OOD** (`noise=0.012`). Meanwhile, a simple 30-line proportional stiffness cap + slip integrator generalized at `83.23` OOD!
3. **The Prose-Hint Paradox**: Giving small models (`Flash-Lite`) text-only algorithmic hints *lowered* performance (`36.87 → 32.65` on the classic suite) because a single sign flip in from-scratch physics/graph code collapses returns to zero.
4. **Verified Nano Primitives + `AutoTuner` Empower Small Models (`38.01 → 80.85` NH-Score in `34.8` SLOC)**: Separating **structure** (`nanoheuristic.primitives`) from **continuous constants** (gradient-free `AutoTuner`) jumps `42.8` points across all 8 tasks.
5. **Why `H-Eval` Weights Blind OOD (`45%`) &gt; ID (`35%`)**: On ID alone, color shortcuts (`vision_shapetex`), dead-reckoning (`dex_bimanual_handover: 88.9 ID → 45.0 OOD`), and razor-thin safety margins (`plan_logistics`) look deceptively strong; blind distribution-shifted OOD immediately separates memorization from physics/algorithmic truth.

Full analysis in **[`docs/REFLECTIONS.md`](docs/REFLECTIONS.md)**.

---

## Hack the 14-Line Nano Baseline in 30s

```bash
git clone https://github.com/WayneJin0918/NanoHeuristic.git
cd NanoHeuristic
pip install -e ".[dev]"

# 1. Run the 8-task Nano Baseline (14.4 avg SLOC) or Dexterous track only (<5s on CPU!)
nanoheuristic suite --dir nanoheuristic/solutions/baseline --tier nano_baseline --track all
nanoheuristic suite --dir nanoheuristic/solutions/small_harness --tier small_harness --track dex

# 2. Copy the 6-to-14 line baselines and start climbing the leaderboard!
cp -r nanoheuristic/solutions/baseline nanoheuristic/solutions/my_attempt
nanoheuristic diagnose --task dex_inhand_rotate --solution nanoheuristic/solutions/my_attempt/dex_inhand_rotate.py --with-kit
nanoheuristic autotune --task dex_inhand_rotate --solution nanoheuristic/solutions/my_attempt/dex_inhand_rotate.py --rounds 2

# 3. Launch the Interactive Blog & Real-Time 3-Finger Hand / Push-T Browser Playground
python3 -m http.server 8000  # Open http://localhost:8000/index.html & http://localhost:8000/demo.html
```

---

## Minimalist Architecture (`nanoheuristic/`)

- [`nanoheuristic/eval.py`](nanoheuristic/eval.py): AST `IntegrityGuard`, 5-pillar `NH-Score`, `evaluate_suite(--track all|dex|classic)`, and `verify_submission()`.
- [`nanoheuristic/opt.py`](nanoheuristic/opt.py): `FailureSlicer` diagnostics + derivative-free coordinate `AutoTuner` (`--id-only`).
- [`nanoheuristic/primitives.py`](nanoheuristic/primitives.py): Verified pure-NumPy primitives (3-finger cyclic gaiting, orbiting Push-T, energy swing-up, color-invariant shape/texture + RBF ridge, vectorized 7×7 Hex Laplacian resistance, grid BFS).
- [`nanoheuristic/tasks/`](nanoheuristic/tasks/): 8 self-contained `@register_task` benchmarks (`4 dex + 4 classic`) — adding a new community task requires **only 1 file**.

---

## Citation &amp; Acknowledgements

If you find **NanoHeuristic** useful, please cite **Jiayi Weng's foundational Heuristic Learning work** first and foremost, alongside NanoHeuristic:

```bibtex
@misc{weng2026beating_neural_networks_with_code,
  title        = {{Beating Neural Nets with Code}},
  author       = {Weng, Jiayi},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://trinkle23897.github.io/beating-neural-nets/}},
  note         = {Blog post and code at \url{https://github.com/Trinkle23897/beating-neural-nets}}
}

@software{jin2026nanoheuristic,
  title        = {{NanoHeuristic: Ultra-Minimalist Benchmark, Evaluation and Optimization Harness for Heuristic Learning}},
  author       = {Jin, Weiyang},
  year         = {2026},
  month        = dec,
  url          = {https://github.com/WayneJin0918/NanoHeuristic}
}
```
