<div align="center">

<h1>NanoHeuristic</h1>
<h3>16 项跨领域启发式学习基准 · 平均 6.9 行极简刷榜起点 · 零神经网络 · 零梯度下降</h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/致敬与灵感来源-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/上游致敬仓库-Trinkle23897%2Fbeating--neural--nets-202124?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="demo.html"><img src="https://img.shields.io/badge/交互式%203D%20%2B%20神秘优化器沙盒-在线体验-1A73E8?style=flat-square" alt="Demo" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/README-English-202124?style=flat-square" alt="English" /></a>
</p>

<img src="assets/nanoheuristic_10s_hero.gif" alt="NanoHeuristic 10s High-Kinetic Hero Demo" width="94%" />

<sub><i>26-DoF 3D MuJoCo 灵巧手单卡聚焦 → 4×4 全 16 项实机矩阵（3D 灵巧手、Dactyl 92 触觉、3D 单足跳跃、Fisher/单样本/语义分割零 NN 视觉、`Muon+Lion` 神秘优化器、`RankGauss` 表格、`Hampel-FFT` 时序、`LinUCB`、`2048`、`Hex`）→ 448 并发纯代码世界旋涡聚拢 → NanoHeuristic。</i></sub>

</div>

---

## 致敬 Jiayi Weng（`@trinkle23897`）与极简仓库设计

本项目直接致敬 **Jiayi Weng（[`@trinkle23897`](https://github.com/Trinkle23897)）** 的 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) 与 [`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)。我们将全套代码精简为 **4 个单文件赛道模块（共 16 项任务）**，提供平均仅 **6.9 行 Python（5~9 行）** 的极简 `nano_baseline` 供社区一键刷点：

| 档位 | 说明 | `dex` (6) | `vision` (3) | `ml_opt` (4) | `ctrl_game` (3) | 平均行数 | **16 任务总 NH-Score** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nano_baseline`** | **极简刷榜起点（`v30`）** | 35.56 | 61.08 | 50.09 | 30.12 | **6.9 行** | **42.95** |
| **`small_harness`** | **可验证原语 + `AutoTuner`（`v31`）** | **86.72** | **80.33** | **82.96** | **75.63** | **29.9 行** | **82.50** |
| **`oracle_xhigh`** | **纯代码零 NN Oracle（`v32`）** | **90.80** | **88.80** | **83.11** | **88.82** | **79.6 行** | **88.13** |
