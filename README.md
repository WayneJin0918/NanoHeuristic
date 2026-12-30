<div align="center">

<h1>NanoHeuristic</h1>
<h3>16-Benchmark Panoramic Suite, H-Eval &amp; 6.9-Line Starter Baselines for Heuristic Learning<br/><sub>6 Real-3D MuJoCo Hands/Hopper · 3 Zero-NN Vision · 4 Mysterious Optimizer/ML Settings · 3 Physics &amp; Games · Zero Neural Nets · Zero Gradients</sub></h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/Inspired%20by-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/Upstream%20Inspiration-Trinkle23897%2Fbeating--neural--nets-202124?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="index.html"><img src="https://img.shields.io/badge/Blog%20%26%2010s%20Hero%20Demo-Live-1A73E8?style=flat-square" alt="Blog & Demo" /></a>
  <a href="docs/REFLECTIONS.md"><img src="https://img.shields.io/badge/16--Task%20Oracle-88.13%20NH%20(3D%20Dex%2090.80)-1F9D55?style=flat-square" alt="88.13 NH" /></a>
  <a href="nanoheuristic/primitives.py"><img src="https://img.shields.io/badge/Small%2BHarness-82.50%20NH%20in%2029.9%20SLOC-7C3AED?style=flat-square" alt="82.50 Small Harness" /></a>
  <a href="nanoheuristic/solutions/baseline"><img src="https://img.shields.io/badge/Nano%20Baseline-6.9%20Avg%20SLOC%20(5--9%20Lines!)-C96442?style=flat-square" alt="6.9 Avg SLOC" /></a>
  <a href="README_ZH.md"><img src="https://img.shields.io/badge/文档-中文-1A73E8?style=flat-square" alt="中文文档" /></a>
</p>

<br />

<img src="assets/nanoheuristic_10s_hero.gif" alt="NanoHeuristic 10s High-Kinetic Hero Demo" width="94%" />

<sub><i>Single 26-DoF 3D MuJoCo ShadowHand rollout → 4×4 live 16-benchmark matrix (3D ShadowHand, OpenAI Dactyl 92-Tactile, Raibert 3D Hopper, Zero-NN Fisher/One-Shot/Retinex Vision, Muon+Lion Mystery Optimizer, RankGauss Tabular, Hampel-FFT Time-Series, LinUCB, 2048, Hex) → 448 parallel pure-code worlds → NanoHeuristic.</i></sub>

</div>

<br />

## Tribute to Jiayi Weng (`@trinkle23897`)

**NanoHeuristic** is built in tribute to **Jiayi Weng ([`@trinkle23897`](https://github.com/Trinkle23897))** and his landmark work [**Beating Neural Nets with Code**](https://trinkle23897.github.io/beating-neural-nets/) ([**`Trinkle23897/beating-neural-nets`**](https://github.com/Trinkle23897/beating-neural-nets)), where pure agent-written code — with **zero neural networks and zero gradient descent** — beats AlexNet on ImageNet-1K (`66.0%`), ResNet-20 on CIFAR-100 (`72.07%` in `1.62 MB`), CNNs/RL across Atari, MuJoCo, 19×19 Go, and spins a falling pen in `365` bytes.

**What This Lean Repository Provides**:
1. **16 Diverse Benchmarks (`4 × 4` Suite across 4 Tracks) with `6.9`-SLOC Starter Baselines**:
   - **`dex` (6 Real-3D MuJoCo Embodied Tasks)**: 28-DoF `Door`, 26-DoF `Hammer`, 30-DoF `Relocate`, 24-DoF `Pen Twirl`, 20-DoF OpenAI Dactyl `92-Tactile Cube`, and 3D `Hopper-v5` Raibert Hopping.
   - **`vision` (3 Zero-NN Vision Tasks)**: 12-Class `Shape×Texture` (broken color shortcuts), Omniglot-style `20-Way 1-Shot Glyph`, and CamVid-style `Dense Semantic Segmentation (mIoU)`.
   - **`ml_opt` (4 Mysterious Optimizer & ML Settings)**: `opt_mystery` (discovering 20-line **`Lion sign()` + `Muon` Newton-Schulz** matrix optimizers immune to `25×` OOD gradient scale & Cauchy spikes -> **`99.71 NH`**!), `ml_tabular` (**`RankGauss`** quantile invariance under `20σ` outliers & XOR interactions), `ml_timeseries` (**Hampel-FFT** despiked forecasting), and `ml_bandit` (non-stationary **Discounted LinUCB**).
   - **`ctrl_game` (3 Physics & Strategy Games)**: Nonlinear `Cart-Pole Swing-Up`, `7×7 Hex`, and Stochastic `4×4 2048`.
2. **Principled `H-Eval` (`0.35·ID + 0.45·Blind_OOD + 0.10·Speed + 0.10·Parsimony` + AST `IntegrityGuard`)**.
3. **Small-Model Empowerment (`29.9` SLOC `small_harness` reaches `82.50 NH` vs `88.13 NH` Oracle — closing `87.5%` of the gap!)**.

---

## 16-Task Blind-OOD Leaderboard (`ID / Blind OOD / NH-Score [SLOC]`)

| Track | Task | Blind OOD Shift | `nano_baseline` (`6.9L`) | `small_harness` (`29.9L`) | `oracle_xhigh` (`79.6L`) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **`dex`** | `adroit_door` | 28-DoF Door (2.2× stiff latch/hinge) | 10.3 / 11.0 / **28.6** `[8]` | 90.7 / 81.5 / **88.4** `[66]` | **95.8 / 92.6 / 95.2** `[116]` |
| **`dex`** | `adroit_hammer` | 26-DoF Hammer (1.4× mass, 1.8× nail) | 4.3 / 5.3 / **23.9** `[9]` | 97.4 / 96.5 / **97.5** `[46]` | **97.3 / 97.0 / 97.7** `[113]` |
| **`dex`** | `adroit_relocate` | 30-DoF Sphere (1.4× mass, 0.7× friction) | 15.7 / 16.7 / **33.0** `[8]` | **100 / 100 / 100.0** `[43]` | 100 / 96.7 / **98.5** `[88]` |
| **`dex`** | `adroit_pen` | 24-DoF Pen Twirl (heavier slippery pen) | 28.1 / 24.1 / **40.7** `[7]` | 83.1 / **63.3** / **77.6** `[19]` | **97.7** / 59.8 / **81.1** `[93]` |
| **`dex`** | `dactyl_block` | 20-DoF Dactyl + 92 Tactile Cube | 19.1 / 25.5 / **38.2** `[7]` | 75.0 / 67.9 / **76.8** `[27]` | **100 / 82.9 / 92.3** `[107]` |
| **`dex`** | `loco_hopper` | 3D `Hopper-v5` (+30% mass, slippery floor) | 36.2 / 36.3 / **49.0** `[5]` | 86.8 / **65.7** / **80.0** `[13]` | **88.8** / 64.2 / **80.0** `[34]` |
| **`vision`** | `vision_shapetex` | 12-Class RGB (inverted color shortcuts) | 56.9 / 28.5 / **52.8** `[8]` | 96.7 / 59.0 / **80.0** `[28]` | **98.6 / 77.7 / 89.5** `[118]` |
| **`vision`** | `vision_oneshot` | 20-Way 1-Shot Glyph (±25° rot + shear) | 63.0 / 29.3 / **55.2** `[6]` | 96.3 / 73.3 / **86.7** `[9]` | **100 / 91.0 / 91.5** `[74]` |
| **`vision`** | `vision_seg` | 5-Class Scene Seg (twilight + cast shadow) | 88.8 / 53.7 / **75.3** `[7]` | 77.1 / 60.9 / **74.4** `[28]` | **98.6 / 68.6 / 85.4** `[67]` |
| **`ml_opt`** | `opt_mystery` | Optimizer Rule (25× scale + Cauchy spikes) | 31.8 / 25.3 / **42.5** `[5]` | **100 / 99.4 / 99.7** `[20]` | 100 / 98.4 / **99.3** `[34]` |
| **`ml_opt`** | `ml_tabular` | Zero-GD Tabular (NaNs, XOR, 20σ outliers) | 63.3 / 54.0 / **66.5** `[8]` | 78.8 / **78.3** / **82.8** `[19]` | **83.3** / 74.7 / **82.8** `[39]` |
| **`ml_opt`** | `ml_timeseries` | Seasonal Forecast (±8σ spikes + shift) | 41.9 / 40.7 / **53.0** `[5]` | 93.4 / 73.6 / **78.6** `[31]` | **98.0 / 91.0 / 86.3** `[58]` |
| **`ml_opt`** | `ml_bandit` | Contextual Bandit (abrupt regime flips) | 34.8 / 13.8 / **38.4** `[9]` | **80.6 / 50.1 / 70.8** `[25]` | 63.7 / 48.4 / **64.1** `[48]` |
| **`ctrl_game`** | `control_pendulum` | Cart-Pole Swing-Up (+25% mass + wind) | 1.3 / 1.0 / **20.9** `[7]` | 91.3 / 64.6 / **81.0** `[40]` | **93.9 / 85.1 / 91.2** `[100]` |
| **`ctrl_game`** | `game_hexgrid` | 7×7 Hex (2-ply tactical opponent) | 0.0 / 0.0 / **20.0** `[7]` | 100 / 85.0 / **91.2** `[43]` | **100 / 95.0 / 97.8** `[120]` |
| **`ctrl_game`** | `game_2048` | 4×4 2048 (35% 4-spawns + corner pressure) | 37.1 / 36.6 / **49.4** `[5]` | 45.0 / 42.1 / **54.7** `[22]` | **72.4 / 78.7 / 77.6** `[65]` |
| **ALL 16** | **Suite Mean** | **4 Tracks (`dex`, `vision`, `ml_opt`, `ctrl_game`)** | 33.3 / 25.1 / **42.95** `[6.9]` | 87.0 / 72.6 / **82.50** `[29.9]` | **93.0 / 81.4 / 88.13** `[79.6]` |

---

## Play &amp; Hack in 30 Seconds

```bash
pip install -e ".[dev]"

# Evaluate all 16 tasks (~18s on CPU!) or filter by track: dex | vision | ml_opt | ctrl_game
nanoheuristic suite --dir nanoheuristic/solutions/baseline --tier nano_baseline --track all
nanoheuristic suite --dir nanoheuristic/solutions/small_harness --tier small_harness --track ml_opt

# Diagnose failure slices & derivative-free autotune PARAMS (strictly --id-only!)
nanoheuristic diagnose --task opt_mystery --solution nanoheuristic/solutions/baseline/opt_mystery.py --with-kit
nanoheuristic autotune --task opt_mystery --solution nanoheuristic/solutions/small_harness/opt_mystery.py --rounds 2
```

## Minimal Repository Layout

```text
nanoheuristic/
  eval.py, opt.py, primitives.py, render3d.py, cli.py   # Core H-Eval, AutoTuner, Eigengrasp/ML primitives & 3D EGL renderer
  tasks/{mujoco_dex,vision_cv,ml_opt,ctrl_game}.py      # All 16 tasks cleanly grouped into 4 track modules
  solutions/{baseline,small_harness,oracle}/            # 6.9-SLOC starters, 29.9-SLOC primitive policies, 79.6-SLOC Oracles
assets/nanoheuristic_10s_hero.{mp4,gif}                 # 60fps 10s high-kinetic showcase + 3D MuJoCo comparison clips
index.html, demo.html, docs/REFLECTIONS.md              # Bilingual research blog, interactive sandbox & empirical notes
```

## Citation

```bibtex
@misc{weng2026beating_neural_networks_with_code,
  title        = {{Beating Neural Nets with Code}},
  author       = {Weng, Jiayi},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://trinkle23897.github.io/beating-neural-nets/}},
  note         = {GitHub: \url{https://github.com/Trinkle23897/beating-neural-nets}}
}
```
