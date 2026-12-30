<div align="center">

<h1>NanoHeuristic</h1>
<h3>真实 3D MuJoCo 拟人灵巧手（20–30 DoF ShadowHand）+ 经典跨模态启发式学习基准与极简刷榜平台</h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/致敬与灵感来源-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/上游致敬仓库-Trinkle23897%2Fbeating--neural--nets-202124?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="demo.html"><img src="https://img.shields.io/badge/真实%203D%20灵巧手视频实验室-在线观看-1A73E8?style=flat-square" alt="3D Demo" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/README-English-202124?style=flat-square" alt="English" /></a>
</p>

<img src="assets/demos/shadowhand_5task_ood_hero.gif" alt="Real 3D MuJoCo ShadowHand OOD Rollouts" width="98%" />

<sub><i>真实 3D MuJoCo GPU-EGL 双机位渲染（含指尖接触特写画中画）：约 100 行纯 Python 代码（零神经网络、零 VR 遥操作演示、零梯度下降）在<b>隐藏物理偏移 OOD</b> 下打通 28-DoF 扭锁开门（<code>95.2 NH</code>）、26-DoF 抓锤敲钉（<code>97.7 NH</code>）、30-DoF 五指抓球悬停（<code>98.5 NH</code>）、24-DoF 手内转笔（<code>80.5 NH</code>）与 20-DoF OpenAI Dactyl 92 触觉魔方旋转（<code>92.3 NH</code>）。</i></sub>

</div>

---

## 致敬 Jiayi Weng（`@trinkle23897`）

本项目直接致敬 **Jiayi Weng（[`@trinkle23897`](https://github.com/Trinkle23897)）** 的 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) 及开源仓库 [`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)，并将其纯代码启发式学习（Heuristic Learning）范式推向高自由度 **真实 3D MuJoCo 拟人灵巧手（Adroit + OpenAI Dactyl）**，同时提供平均仅 **7.8 行（灵巧手）/ 13.1 行（全套 9 任务）** 的极简 `nano_baseline` 供社区一键刷榜与渲染 3D 对比视频（`MUJOCO_GL=egl nanoheuristic render`）。

### 9 任务盲测总榜（5 项真实 3D ShadowHand + 4 项经典跨模态）

| 档位 | 说明 | 3D 灵巧手 OOD | 经典 OOD | **总 ID** | **盲测 OOD** | 平均代码行数 | **总 NH-Score** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nano_baseline`** | **极简刷榜起点（`v20`）** | 16.54 | 8.82 | 16.86 | **13.11** | **13.1 行** *(灵巧手 7.8 行!)* | **31.80** |
| **`small_harness`** | **小模型脚手架 + `AutoTuner`（`v21`）** | 15.59 | 66.14 | 49.16 | **38.05** | **32.9 行** | **54.03** |
| **`oracle_xhigh`** | **最高档纯代码 Oracle（`v22`）** | **85.49** | **83.64** | **97.01** | **84.67** | **105.7 行** | **91.73** |
