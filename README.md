<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/logo_wordmark_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/logo_wordmark_light.svg" />
  <img alt="NanoHeuristic Logo" src="assets/brand/logo_wordmark_dark.svg" width="540" />
</picture>

<h3>Simple, Practical &amp; Compliant Heuristic Learning Evaluation via the Heuristic Learning Index (HLI)<br/><sub>16 Real Arenas vs. 8 Deep Learning Architecture Families · Jointly Evaluating Total Learning Cost (LCU) × Program Size (Bytes &amp; Zlib MDL) × Blind-OOD Effectiveness</sub></h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/Inspired%20by-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/Upstream-Trinkle23897%2Fbeating--neural--nets-111827?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="docs/HLI_CHARTER.md"><img src="https://img.shields.io/badge/Heuristic%20Learning%20Index-77.95%20%5BS%5D%20(vs%20NN--Ref%2042.5)-10B981?style=flat-square" alt="HLI 77.95" /></a>
  <a href="benchmarks/v62_oracle_hli.json"><img src="https://img.shields.io/badge/Vs%20H200%20PyTorch%20NNs-16%2F16%20OOD%20Wins%20(167x%20Smaller)-38BDF8?style=flat-square" alt="16/16 Wins" /></a>
  <a href="README_ZH.md"><img src="https://img.shields.io/badge/文档-中文-1A73E8?style=flat-square" alt="中文文档" /></a>
</p>

<br />

<img src="assets/nanoheuristic_10s_hero.gif" alt="NanoHeuristic" width="94%" />

</div>

<br />

## Our Goal &amp; The Heuristic Learning Index (`HLI`)

Inspired by **Jiayi Weng ([`@trinkle23897`](https://github.com/Trinkle23897))**'s [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ([`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)), **NanoHeuristic** builds a **Simple (`简单`), Practical (`实效`), and Compliant (`合规`)** Heuristic Learning benchmark ecosystem scalable to arbitrary real-world tasks (`register_simple_task` in **10 lines of Python** — see [docs/HLI_CHARTER.md](docs/HLI_CHARTER.md)).

Instead of evaluating raw accuracy in isolation (which rewards **50 KB spaghetti code** and **million-token brute-force evolutionary search**), every submission is scored by the **Heuristic Learning Index (`HLI` $\in [0, 100]$)**:

$$\text{HLI}(p, \mathcal{L}) = G_{\text{comp}}(p, \mathcal{L}) \times \left[ 0.55\,\mathcal{Q}(p) + \min\!\left(1, \frac{\mathcal{Q}(p)}{45}\right) \cdot \Big( 0.25\,\mathcal{P}(p) + 0.20\,\mathcal{E}(\mathcal{L}) \Big) \right]$$

- **`G_comp` (3-Layer Compliance Gate)**: Static AST Zero-NN/Zero-Autograd/Zero-IO sandbox + **Shannon Byte-Entropy Anti-Weight-Smuggling Guard** (blocks base64/binary smuggled weights & `>2000`-element lookup tables) + **SHA-256 Zero-OOD-Leakage `LearningLedger`** (`ood_eval_trials == 0`).
- **`HLI-Q` (55% · Final Effectiveness)**: OOD-prioritized capability ($0.35 S_{\text{ID}} + 0.65 S_{\text{OOD}}$) + Neural-Net Duel Ratio ($\rho_{\text{NN}}$ vs. H200 PyTorch opponents) + real-time execution latency.
- **`HLI-P` (25% · Program Size &amp; Code Parsimony)**: Joint Minimum-Description-Length decay over executable `code_bytes`, `zlib_bytes` (Kolmogorov/MDL proxy), `ast_nodes`, and `SLOC`.
- **`HLI-E` (20% · Total Learning Process Economy)**: Pareto economy over **Learning Cost Units** ($\text{LCU} = \frac{T_{\text{tokens}}}{4000} + \frac{N_{\text{id\_trials}}}{8} + \frac{T_{\text{wall\_sec}}}{15}$).

| Tier | Mean Size (`Zlib MDL`) | Mean Learning Cost `LCU` | `ID / OOD` Score | `HLI-Q` | `HLI-P` | `HLI-E` | **Composite `HLI`** | OOD Wins vs PyTorch NNs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0_seed`** (`benchmarks/v60_seed_hli.json`) | `262 B` (`180 B`) | `0.21 LCU` | `25.5 / 16.6` | `25.1` | `100.0` | `97.3` | **`36.53 [D]`** | `1 / 16` |
| **`v1_evolved`** (`benchmarks/v61_evolved_hli.json`) | `1.2 KB` (`538 B`) | `2.76 LCU` | `62.6 / 52.7` | `61.1` | `95.7` | `84.1` | **`69.57 [A]`** | **`11 / 16` (`511×` smaller)** |
| **`v2_oracle`** (`benchmarks/v62_oracle_hli.json`) | `3.7 KB` (`1.3 KB`) | `12.64 LCU` | **`86.3 / 80.7`** | **`85.4`** | `73.7` | `62.8` | **`77.95 [S]`** | **`16 / 16` (`167×` smaller)** |
| *H200 PyTorch Neural Nets (Unconstrained Ref)* | *`622 KB` float32* | *`~140 LCU` eq.* | *`70.8 / 44.6`* | *`56.2`* | *`9.2`* | *`23.5`* | *`0.0` (`42.5` ref)* | *8 Architecture Families* |

---

## 16-Arena `v2_oracle` Heuristic Learning Index (`HLI`) Leaderboard

| Track | Arena | PyTorch NN (`Weights`) | Code Size (`Zlib MDL`) | Learning Cost `LCU` | `ID / OOD` vs NN | **`HLI` (`Q / P / E`)** |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **`robotics`** | `franka_kitchen` | 3D Panda MLP (`329KB`) | `4.9KB` (`1685B` zlib) | `13.3` (`42K` tok) | **87.5 / 66.1** vs 41.2/9.7 | **72.9 `[A]`** (`80/66/62`) |
| **`robotics`** | `ant_maze_nav` | 3D AntMaze MLP (`378KB`) | `3.5KB` (`1459B` zlib) | `11.6` (`36K` tok) | **95.6 / 92.8** vs 73.8/25.7 | **83.1 `[S]`** (`95/72/64`) |
| **`robotics`** | `humanoid_run` | 3D Humanoid MLP (`626KB`) | `3.2KB` (`1411B` zlib) | `11.1` (`33K` tok) | **99.9 / 79.8** vs 38.5/17.3 | **80.9 `[S]`** (`90/74/65`) |
| **`robotics`** | `cheetah_sprint` | HalfCheetah MLP (`284KB`) | `4.4KB` (`1690B` zlib) | `13.3` (`42K` tok) | **86.1 / 76.9** vs 68.8/36.2 | **75.7 `[A]`** (`85/66/62`) |
| **`robotics`** | `walker_biped` | Walker2d MLP (`284KB`) | `2.6KB` (`1031B` zlib) | `10.3` (`30K` tok) | **99.6 / 86.3** vs 88.9/72.4 | **82.7 `[S]`** (`90/80/66`) |
| **`robotics`** | `adroit_door` | 28-DoF Door MLP (`328KB`) | `5.1KB` (`1513B` zlib) | `16.4` (`43K` tok) | **95.8 / 92.6** vs 79.3/61.2 | **80.5 `[S]`** (`95/66/58`) |
| **`robotics`** | `adroit_hammer` | 26-DoF Hammer MLP (`333KB`) | `4.9KB` (`1389B` zlib) | `16.5` (`42K` tok) | **97.9 / 97.8** vs 95.5/87.3 | **80.1 `[S]`** (`94/67/58`) |
| **`robotics`** | `adroit_relocate` | 30-DoF Sphere MLP (`330KB`) | `3.5KB` (`1152B` zlib) | `13.9` (`34K` tok) | **97.1 / 94.4** vs 74.3/57.3 | **83.9 `[S]`** (`97/75/61`) |
| **`robotics`** | `dactyl_tactile` | 92-Touch Cube MLP (`448KB`) | `4.7KB` (`1722B` zlib) | `16.7` (`42K` tok) | **89.8 / 77.5** vs 64.1/34.2 | **75.5 `[A]`** (`86/66/57`) |
| **`vision`** | `cifar10_real` | 4-Layer ConvNet (`1.00MB`) | `4.9KB` (`1500B` zlib) | `13.7` (`43K` tok) | **61.0 / 48.8** vs 73.5/37.8 | **61.2 `[B]`** (`59/67/61`) |
| **`vision`** | `fmnist_real` | LeNet-BN ConvNet (`1.65MB`) | `4.4KB` (`1502B` zlib) | `13.3` (`41K` tok) | **85.5 / 83.6** vs 85.9/50.4 | **77.1 `[A]`** (`87/68/62`) |
| **`vision`** | `omniglot_real` | 4-Block ProtoNet (`437KB`) | `2.9KB` (`1178B` zlib) | `10.4` (`31K` tok) | **88.6 / 69.1** vs 80.8/37.8 | **77.5 `[A]`** (`82/78/66`) |
| **`discovery`** | `code_vs_gpt` | Causal `GPT` (`1.39MB`) | `2.6KB` (`1208B` zlib) | `9.8` (`28K` tok) | **55.1 / 46.4** vs 42.1/27.9 | **67.6 `[B]`** (`62/80/67`) |
| **`discovery`** | `pde_vs_fno` | Fourier `FNO-1D` (`1.09MB`) | `1.3KB` (`790B` zlib) | `8.1` (`21K` tok) | **100.0 / 99.5** vs 97.2/34.5 | **93.3 `[SS]`** (`100/98/70`) |
| **`discovery`** | `train_real_mlp` | `AdamW` on 76K MLP (`298KB`) | `1.8KB` (`740B` zlib) | `9.0` (`25K` tok) | **79.4 / 80.0** vs 78.8/74.6 | **78.7 `[S]`** (`77/91/68`) |
| **`discovery`** | `hex_vs_convnet` | Residual `HexConvNet` (`756KB`) | `4.9KB` (`1450B` zlib) | `14.9` (`43K` tok) | **62.5 / 100.0** vs 50.0/50.0 | **76.6 `[A]`** (`87/66/60`) |
| **ALL 16** | **16-Arena Mean** | **H200 PyTorch NNs (`622KB`)** | `3.7KB` (`1339B` zlib) | `12.6 LCU` | **86.3 / 80.7** vs 70.8/44.6 | **77.95 `[S]`** (`85/74/63`) |

---

## Quickstart: Audited Learning, HLI Evaluation &amp; 10-Line Task Onboarding

```bash
pip install -e ".[dev]"

# 1. Run full 16-arena HLI evaluation (Quality Q + Parsimony P + Learning Economy E + Compliance)
OMP_NUM_THREADS=8 nanoheuristic suite --dir nanoheuristic/solutions/oracle --tier v2_oracle

# 2. Run an audited ID-only Heuristic Learning loop (FailureSlicer -> AutoTuner -> SHA-256 Ledger -> Blind OOD HLI)
nanoheuristic learn --task pde_vs_fno --solution nanoheuristic/solutions/small_harness/pde_vs_fno.py --tokens 4200 --rounds 2

# 3. Verify 3-layer compliance & HLI ledger integrity of any benchmark submission
nanoheuristic verify-submission benchmarks/v62_oracle_hli.json
```

See **[docs/HLI_CHARTER.md](docs/HLI_CHARTER.md)** for the 10-line `register_simple_task` SDK and multi-domain scaling roadmap.
