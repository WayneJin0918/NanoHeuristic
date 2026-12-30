<div align="center">

<h1>NanoHeuristic</h1>
<h3>真实 3D MuJoCo 拟人灵巧手（20–30 DoF ShadowHand）+ 经典跨模态启发式学习基准与极简刷榜平台</h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/致敬与灵感来源-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/上游致敬仓库-Trinkle23897%2Fbeating--neural--nets-202124?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="demo.html"><img src="https://img.shields.io/badge/真实%203D%20影棚级灵巧手实验室-在线观看-1A73E8?style=flat-square" alt="3D Demo" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/README-English-202124?style=flat-square" alt="English" /></a>
</p>

<img src="assets/demos/shadowhand_5task_ood_hero.gif" alt="Studio Real 3D MuJoCo ShadowHand OOD Rollouts" width="98%" />

<sub><i>影棚级三点布光 3D MuJoCo GPU-EGL 双机位渲染（含动态目标追踪 <code>CONTACT CAM</code> 微距画中画与完成度进度条）：纯 Python 代码（零神经网络、零 VR 遥操作演示、零梯度下降）在<b>隐藏物理偏移 OOD</b> 下打通 28-DoF 扭锁开门（<code>95.2 NH</code>）、26-DoF 抓锤敲钉（<code>97.7 NH</code>）、30-DoF 五指抓球悬停（43 行 `small_harness` 达 <code>100.0 NH</code> 反杀 88 行 Oracle！）、24-DoF 手内转笔（<code>81.1 NH</code>）与 20-DoF OpenAI Dactyl 92 触觉魔方旋转（<code>92.3 NH</code>）。</i></sub>

</div>

---

## 致敬 Jiayi Weng（`@trinkle23897`）

本项目直接致敬 **Jiayi Weng（[`@trinkle23897`](https://github.com/Trinkle23897)）** 的 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) 及开源仓库 [`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)，并将其纯代码启发式学习（Heuristic Learning）范式推向高自由度 **真实 3D MuJoCo 拟人灵巧手（Adroit + OpenAI Dactyl）**，同时提炼出**可验证 3D 拟人特征抓取（Eigengrasp）与阻抗原语库**（使 ~40 行小模型脚手架在 3D 灵巧手赛道从 `32.44` 跃升至 **`88.07 NH`**，抹平 **91.9%** 的前沿差距！），并提供平均仅 **7.8 行（灵巧手）/ 13.1 行（全套 9 任务）** 的极简 `nano_baseline` 供社区一键刷榜与渲染高清 3D 对比视频（`MUJOCO_GL=egl nanoheuristic render`）。

### 9 任务盲测总榜（5 项真实 3D ShadowHand + 4 项经典跨模态）

| 档位 | 说明 | 3D 灵巧手 NH *(OOD)* | 经典 NH *(OOD)* | **总 ID** | **盲测 OOD** | 平均代码行数 | **总 NH-Score** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nano_baseline`** | **极简刷榜起点（`v20`）** | 32.86 *(16.54)* | 30.47 *(8.82)* | 16.86 | **13.11** | **13.1 行** *(灵巧手 7.8 行!)* | **31.80** |
| **`small_harness`** | **3D 特征抓取原语库 + `AutoTuner`（`v21`）** | **88.07** *(81.86)* | **81.10** *(66.14)* | **90.14** | **74.87** | **40.4 行** | **84.97** |
| **`oracle_xhigh`** | **最高档纯代码 Oracle（`v22`）** | **92.96** *(85.79)* | **90.26** *(83.64)* | **97.01** | **84.83** | **108.3 行** | **91.76** |
