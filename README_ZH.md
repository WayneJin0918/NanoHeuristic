<div align="center">

<h1>NanoHeuristic</h1>
<h3>用 KB 级纯数学与物理代码正面击败 16 个真实训练的 PyTorch 神经网络<br/><sub>16 项大满贯真实竞技场 · 9 个 3D MuJoCo 家庭机械臂/四足迷宫/全身人形/灵巧手 · 3 大真实视觉集 · 正面击败 Causal GPT、傅里叶神经算子 FNO-1D、AdamW 与残差卷积网络 · 零反向传播</sub></h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/致敬与灵感-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/上游仓库-Trinkle23897%2Fbeating--neural--nets-111827?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="benchmarks/v52_oracle_grandslam.json"><img src="https://img.shields.io/badge/对决%20H200%20PyTorch%20神经网络-16%2F16%20大满贯全胜%20(%2B36.1%20OOD)-10B981?style=flat-square" alt="16/16 Wins" /></a>
  <a href="nanoheuristic/solutions/oracle"><img src="https://img.shields.io/badge/纯代码平均体积-3.7%20KB%20(浓缩%20167x!)-38BDF8?style=flat-square" alt="Pure Code Size" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Docs-English-1A73E8?style=flat-square" alt="English" /></a>
</p>

<br />

<img src="assets/nanoheuristic_10s_hero.gif" alt="NanoHeuristic" width="94%" />

</div>

<br />

## 核心理念：16 竞技场全架构大满贯（致敬 Jiayi Weng `@trinkle23897`）

致敬 **Jiayi Weng（[`@trinkle23897`](https://github.com/Trinkle23897)）** 的 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/)（[`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)），**NanoHeuristic 2.0** 在 NVIDIA H200 上实训了覆盖 **8 大现代深度学习主流架构**（`MLP 具身策略`、`Goal-Conditioned RL`、`Actor-Critic`、`2D ConvNet`、`Metric ProtoNet`、`AlphaGo 残差网络`、`AdamW`、**`35.6 万参数自回归 Causal GPT Transformer`**、**`27.9 万参数傅里叶神经算子 FNO-1D`**）的 **16 个真实 PyTorch 神经网络对手**，用平均仅 **`3.7 KB` 的零梯度纯代码**实现 **16 / 16 盲测大满贯全胜（平均 `80.73 vs 44.64`，体积浓缩 `167×`）**！

---

## 16 项「纯代码 vs. H200 实训 PyTorch 神经网络」大满贯总榜

| 赛道 | 真实竞技场 | H200 实训 PyTorch 对手 (`权重体积`) | `v0_seed` (`262B`) | `v1_evolved` (`1.2KB`) | `v2_oracle` (`3.7KB`, `0-NN`) | PyTorch NN (`ID / OOD`) | 盲测净胜 & 压缩比 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`robotics`** | `franka_kitchen` | 9-DoF 3D Panda MLP (`329 KB`) | 1.5 / 1.5 `[291B]` | 5.4 / 4.7 `[1.3KB]` | **87.5 / 66.1** `[4.9KB]` | 41.2 / 9.7 | **+56.4 胜** (`68×`) |
| **`robotics`** | `ant_maze_nav` | 3D AntMaze Goal-MLP (`378 KB`) | 25.2 / 15.4 `[212B]` | 77.9 / 24.3 `[544B]` | **95.6 / 92.8** `[3.5KB]` | 73.8 / 25.7 | **+67.1 胜** (`108×`) |
| **`robotics`** | `humanoid_run` | 17-DoF 3D Humanoid MLP (`626 KB`) | 7.4 / 7.3 `[214B]` | 65.2 / 71.9 `[2.1KB]` | **99.9 / 79.8** `[3.2KB]` | 38.5 / 17.3 | **+62.5 胜** (`197×`) |
| **`robotics`** | `cheetah_sprint` | HalfCheetah-v5 MLP (`284 KB`) | 11.2 / 4.6 `[196B]` | 10.4 / 4.9 `[1.0KB]` | **86.1 / 76.9** `[4.4KB]` | 68.8 / 36.2 | **+40.7 胜** (`64×`) |
| **`robotics`** | `walker_biped` | Walker2d-v5 MLP (`284 KB`) | 2.3 / 2.5 `[210B]` | 24.3 / 23.5 `[1.7KB]` | **99.6 / 86.3** `[2.6KB]` | 88.9 / 72.4 | **+13.9 胜** (`109×`) |
| **`robotics`** | `adroit_door` | 28-DoF ShadowHand MLP (`328 KB`) | 10.3 / 11.0 `[310B]` | 90.7 / 81.5 `[3.0KB]` | **95.8 / 92.6** `[5.1KB]` | 79.3 / 61.2 | **+31.4 胜** (`64×`) |
| **`robotics`** | `adroit_hammer` | 26-DoF ShadowHand MLP (`333 KB`) | 5.6 / 6.6 `[301B]` | 96.0 / 96.4 `[1.9KB]` | **97.9 / 97.8** `[4.9KB]` | 95.5 / 87.3 | **+10.5 胜** (`69×`) |
| **`robotics`** | `adroit_relocate` | 30-DoF ShadowHand MLP (`330 KB`) | 14.0 / 17.5 `[282B]` | 97.1 / 97.2 `[2.0KB]` | **97.1 / 94.4** `[3.5KB]` | 74.3 / 57.3 | **+37.2 胜** (`94×`) |
| **`robotics`** | `dactyl_tactile` | 20-DoF + 92-Touch MLP (`448 KB`) | 8.6 / 15.9 `[181B]` | 64.8 / 62.3 `[1.1KB]` | **89.8 / 77.5** `[4.7KB]` | 64.1 / 34.2 | **+43.2 胜** (`96×`) |
| **`vision`** | `cifar10_real` | 4-Layer BN-ConvNet (`1.00 MB`) | 29.5 / 23.9 `[268B]` | 54.5 / 37.8 `[350B]` | **61.0 / 48.8** `[4.9KB]` | 73.5 / 37.8 | **+11.0 胜** (`206×`) |
| **`vision`** | `fmnist_real` | LeNet-BN ConvNet (`1.65 MB`) | 66.9 / 67.4 `[268B]` | 81.6 / 72.6 `[350B]` | **85.5 / 83.6** `[4.4KB]` | 85.9 / 50.4 | **+33.2 胜** (`372×`) |
| **`vision`** | `omniglot_real` | 4-Block ProtoConvNet (`437 KB`) | 26.6 / 21.5 `[234B]` | 79.2 / 53.1 `[312B]` | **88.6 / 69.1** `[2.9KB]` | 80.8 / 37.8 | **+31.4 胜** (`150×`) |
| **`discovery`** | `code_vs_gpt` | 2-Layer Causal `GPT` (`1.39 MB`) | 35.5 / 25.7 `[384B]` | 51.7 / 34.0 `[467B]` | **55.1 / 46.4** `[2.6KB]` | 42.1 / 27.9 | **+18.5 胜** (`525×`) |
| **`discovery`** | `pde_vs_fno` | 3-Block Fourier `FNO-1D` (`1.09 MB`) | 87.5 / 5.1 `[521B]` | 80.1 / 58.2 `[805B]` | **100.0 / 99.5** `[1.3KB]` | 97.2 / 34.5 | **+65.0 胜** (`850×`) |
| **`discovery`** | `train_real_mlp` | `AdamW` on Real 76K MLP (`298 KB`) | 76.3 / 39.1 `[101B]` | 79.2 / 80.0 `[1.0KB]` | **79.4 / 80.0** `[1.8KB]` | 78.8 / 74.6 | **+5.4 胜** (`164×`) |
| **`discovery`** | `hex_vs_convnet` | 4-Layer Residual `HexConvNet` (`756 KB`) | 0.0 / 0.0 `[217B]` | 43.8 / 40.0 `[1.7KB]` | **62.5 / 100.0** `[4.9KB]` | 50.0 / 50.0 | **+50.0 胜** (`156×`) |
| **ALL 16** | **16 场全域均值** | **H200 PyTorch 神经网络 (`622 KB`)** | 25.5 / 16.6 `[262B]` | 62.6 / 52.6 `[1.2KB]` | **86.3 / 80.7** `[3.7KB]` | 70.8 / 44.6 | **16/16 全胜 (`167×`)** |
