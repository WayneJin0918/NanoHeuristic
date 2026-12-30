# Empirical Reflections across 16 Heuristic Learning Benchmarks: 3D Hands, Zero-NN Vision & Mysterious ML Optimizers

> **Tribute & Acknowledgement:** Deeply inspired by **Jiayi Weng (`@trinkle23897`)**, [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ([`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)).

---

## 1. Track-Level Summary (`ID / Blind OOD / NH-Score [Mean SLOC]`)

| Track | Tasks | `nano_baseline` (`6.9L`) | `small_harness` (`29.9L`) | `oracle_xhigh` (`79.6L`) |
| :--- | :---: | :---: | :---: | :---: |
| **`dex` (Real 3D MuJoCo Hands & Hopper)** | 6 | 18.9 / 19.8 / **35.56** `[7.3]` | 88.8 / 79.2 / **86.72** `[35.7]` | **96.6 / 82.2 / 90.80** `[91.8]` |
| **`vision` (Zero-NN Classification, 1-Shot & Seg)** | 3 | 69.6 / 37.2 / **61.08** `[7.0]` | 90.0 / 64.4 / **80.33** `[21.7]` | **99.1 / 79.1 / 88.80** `[86.3]` |
| **`ml_opt` (Mystery Optimizer, Tabular, TS, Bandit)** | 4 | 42.9 / 33.5 / **50.09** `[6.8]` | **88.2** / 75.4 / **82.96** `[23.8]` | 86.2 / **78.1** / **83.11** `[44.8]` |
| **`ctrl_game` (Cart-Pole, 7×7 Hex, 4×4 2048)** | 3 | 12.8 / 12.5 / **30.12** `[6.3]` | 78.8 / 63.9 / **75.63** `[35.0]` | **88.8 / 86.2 / 88.82** `[95.0]` |
| **ALL 16 BENCHMARKS** | **16** | 33.3 / 25.1 / **42.95** `[6.9]` | 87.0 / 72.6 / **82.50** `[29.9]` | **93.0 / 81.4 / 88.13** `[79.6]` |

---

## 2. Four Key Findings

1. **The "Mysterious Simplicity" of ML Optimizers & Tabular Heuristics (`ml_opt` Track)**:
   - On `opt_mystery` (ill-conditioned $\kappa=350$ 2D matrix sensing + curved Rosenbrock valleys + `25×` OOD gradient scale & Cauchy spikes), a **5-line vanilla SGD baseline scores `25.3` OOD (`42.5 NH`)**, whereas a **20-line pure-NumPy combination of `Lion` (`sign` of interpolated momentum), MAD spike clipping, and 3-step `Muon` Newton-Schulz matrix orthogonalization ($X \leftarrow 1.5 X - 0.5 X X^\top X$) hits `100.0` ID and `99.35` Blind OOD (`99.71 NH`)** — outperforming a 34-line adaptive-variance `AdaBelief+Muon` Oracle (`98.40` OOD)!
   - Similarly, on `ml_tabular`, **19 lines of `RankGauss` empirical quantile normalization + pairwise products + closed-form Ridge** suffer only a **`0.42`-point OOD drop (`78.75 → 78.33`, `82.81 NH`)** under `20σ` wild outliers and `exp(x)` monotonic skew, beating a 39-line RBF+Poly ensemble (`74.67` OOD).
2. **Zero-NN Computer Vision Beyond Classification (`vision` Track)**:
   - Extending Jiayi Weng's ImageNet/Four-CV-Tasks insight, **9 lines** of moment-whitened HOG (`small_harness/vision_oneshot.py`) lift 20-way 1-shot glyph recognition under affine shear/rotation OOD from `29.3%` (pixel L2) to `73.3%`, while **74 lines** adding multi-angle Chamfer distance transform + balanced Sinkhorn assignment reach **`100.0%` ID and `91.0%` Blind OOD (`91.53 NH`)** with zero neural nets.
3. **20–30 DoF 3D Embodied Manipulation & Dynamic Hopping (`dex` Track)**:
   - Verified **3D Eigengrasp & Raibert symmetry primitives** allow `35.7`-SLOC policies to reach **`86.72 NH`** across 6 real 3D MuJoCo environments (`Door`, `Hammer`, `Relocate`, `Pen`, `Dactyl 92-Touch`, `Hopper-v5`), including a **`100.0 / 100.0` Blind OOD win** by the 43-line `small_harness/adroit_relocate.py`.
4. **Why `6.9`-SLOC Nano Baselines Make Heuristic Learning Hackable**:
   - Keeping every baseline between **5 and 9 lines of Python** exposes each domain's exact failure mode (`color shortcut`, `scale explosion`, `corner deadlock`, `arm gravity sag`) so humans and small coding agents alike can iterate in seconds via `nanoheuristic diagnose` + `autotune`.
