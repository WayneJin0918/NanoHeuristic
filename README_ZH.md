<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/logo_wordmark_dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/brand/logo_wordmark_light.svg" />
  <img alt="NanoHeuristic Logo" src="assets/brand/logo_wordmark_dark.svg" width="540" />
</picture>

<h3>基于 Heuristic Learning Index (HLI) 的「简单 · 实效 · 合规」启发式代码学习评估体系<br/><sub>16 项真实竞技场对决 8 大深度神经网络家族 · 统一综合评估「Learning 过程总消耗 × 程序大小代码量 × 最终盲测泛化效果」</sub></h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/致敬与灵感-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="docs/HLI_CHARTER.md"><img src="https://img.shields.io/badge/Heuristic%20Learning%20Index-77.95%20%5BS%5D%20(对比%20NN参照%2042.5)-10B981?style=flat-square" alt="HLI 77.95" /></a>
  <a href="benchmarks/v62_oracle_hli.json"><img src="https://img.shields.io/badge/对决%20H200%20PyTorch%20神经网络-16%2F16%20全胜%20(浓缩%20167x)-38BDF8?style=flat-square" alt="16/16 Wins" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Docs-English-1A73E8?style=flat-square" alt="English" /></a>
</p>

<br />

<img src="assets/nanoheuristic_10s_hero.gif" alt="NanoHeuristic" width="94%" />

</div>

<br />

## 我们的核心目标与 `Heuristic Learning Index (HLI)` 评估体系

致敬 **Jiayi Weng（[`@trinkle23897`](https://github.com/Trinkle23897)）** 的 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/)，我们的目标是在更多真实下游任务上构建**简单（10 行 `register_simple_task` 接入新任务）、实效（直面 8 大真实 PyTorch 神经网络家族）、合规（AST 零神经网络沙箱 + 香农熵防 Base64 权重偷渡 + SHA-256 零 OOD 泄漏账本）**的启发式学习标准评估体系（详见 [docs/HLI_CHARTER.md](docs/HLI_CHARTER.md)）：

$$\text{HLI}(p, \mathcal{L}) = G_{\text{comp}}(p, \mathcal{L}) \times \left[ 0.55\,\mathcal{Q}(p) + \min\!\left(1, \frac{\mathcal{Q}(p)}{45}\right) \cdot \Big( 0.25\,\mathcal{P}(p) + 0.20\,\mathcal{E}(\mathcal{L}) \Big) \right]$$

- **`HLI-Q`（55% · 最终效果）**：`0.35 * ID + 0.65 * Blind OOD` + 对决实训 PyTorch 神经网络胜率增益 + 实时推理延迟达标率。
- **`HLI-P`（25% · 程序大小与代码量）**：联合度量可执行字节数 `code_bytes`、`zlib_bytes`（最小描述长度 MDL 代理）、语法树复杂度 `ast_nodes` 与有效行数 `SLOC`。
- **`HLI-E`（20% · Learning 过程总消耗）**：审计账本 `LearningLedger` 统一计量合成总 Token 数、ID 评估试验次数与墙钟耗时（$\text{LCU} = T_{\text{tok}}/4000 + N_{\text{id}}/8 + T_{\text{sec}}/15$）。

---

## 16 项大满贯竞技场 `HLI` 三维综合评估总榜（`v2_oracle`）

| 赛道 | 真实竞技场 | PyTorch 神经网络 | 代码体积 (`Zlib MDL`) | 学习总消耗 `LCU` | `ID / OOD` vs NN | **综合 `HLI` (`效果Q/精简P/消耗E`)** |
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
| **ALL 16** | **16 场全域均值** | **H200 PyTorch NNs (`622KB`)** | `3.7KB` (`1339B` zlib) | `12.6 LCU` | **86.3 / 80.7** vs 70.8/44.6 | **77.95 `[S]`** (`85/74/63`) |
