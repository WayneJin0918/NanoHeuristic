<div align="center">

<h1>NanoHeuristic</h1>
<h3>极简启发式学习（Heuristic Learning）评测基准、无梯度优化与社区刷榜平台<br/><sub>具身灵巧手操控（4 任务）+ 经典跨模态 AI（4 任务）· 平均 14.4 行极简 Baseline · 零神经网络 · 零梯度下降</sub></h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/致敬与灵感来源-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/上游致敬仓库-Trinkle23897%2Fbeating--neural--nets-202124?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="index.html"><img src="https://img.shields.io/badge/双语博客%20%26%20灵巧手交互%20Demo-在线体验-1A73E8?style=flat-square" alt="Blog & Demo" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/README-English-202124?style=flat-square" alt="English" /></a>
</p>

</div>

---

## 致敬 Jiayi Weng（`@trinkle23897`）

**NanoHeuristic** 的核心思想与设计直接受 **Jiayi Weng（[`@trinkle23897`](https://github.com/Trinkle23897)）** 开创性的 **Heuristic Learning（启发式学习）** 工作启发并向其致以最高敬意：

- **必读原著博客**：[**Beating Neural Nets with Code**](https://trinkle23897.github.io/beating-neural-nets/)（2026.12.24）及前作 *Learning Beyond Gradients (LBG)*
- **原著开源仓库**：[**`Trinkle23897/beating-neural-nets`**](https://github.com/Trinkle23897/beating-neural-nets)

在《Beating Neural Nets with Code》中，Jiayi Weng 证明了：当 Coding Agent 基于执行反馈直接迭代修改纯代码策略（**全程零神经网络、零梯度下降、推理零 Token**）时，纯代码可以在 ImageNet-1K（237 行 Python 取得 `66.0%`，领先 AlexNet 近 10 个点）、CIFAR-100（`1.62 MB` 达 `72.07%` / 存样本达 `79.66%`）、Atari（*Montezuma's Revenge* `413,929` 分）、MuJoCo（11 项物理控制 7 胜 SAC/TQC）与 19×19 围棋（2,000 行 C++ 对 Pachi 500 胜率 `75.0%`）上正面击败经典深度学习系统。

在此基础上，**NanoHeuristic** 构建了一套笔记本纯 CPU 秒级可跑、**极简代码（平均仅 14.4 行 SLOC 的 `nano_baseline` 供社区直接刷榜）** 的 8 任务评测与小模型平权框架，并特别扩展了 **4 个具身智能与灵巧手接触操控任务（`--track dex`）**！

---

## 8 任务总榜单（具身灵巧手 `dex` + 经典跨模态 `classic`）

所有优化器（`small_harness`、`oracle_xhigh`）严格锁定 `--id-only`，随后在隐藏分布偏移 OOD 上盲测：

| 档位 | 说明 | 灵巧手 OOD | 经典 OOD | **总平均 ID** | **盲测 OOD** | 平均代码行数 | **总 NH-Score** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nano_baseline`** | **极简刷榜起点（`v10`）** | 23.06 | 8.82 | 30.95 | **15.94** | **14.4 行** | **38.01** |
| **`small_harness`** | **纯代码原语库 + `AutoTuner`（`v11`）** | **71.71** | 66.14 | 86.10 | **68.92** | **34.8 行** | **80.85** |
| **`oracle_xhigh`** | **最高档 Oracle `ID-Only`（`v12`）** | 65.27 | **83.64** | **96.08** | **74.45** | 112.9 行 | **86.77** |

- **具身与灵巧手赛道（`--track dex`，基线平均仅 `9.0` 行代码！）**：
  1. `dex_inhand_rotate`（三指灵巧手步态旋转）：6 行基线卡在关节限位（`26.6`）→ 27 行三相位抬指步态原语直冲 **`95.6` NH-Score（OOD `90.2`）**！
  2. `dex_tactile_grasp`（盲触觉防滑防碎抓取）：6 行恒力基线捏碎鸡蛋/滑落重罐（`56.7`）→ 30 行刚度探测+微滑反射取得 **`92.5` NH-Score**；而 **108 行最高档 Oracle 在 ID 拿满 `100.00` 却因过度拟合低噪阈值在 OOD 暴跌至 `2.01`（奥卡姆剃刀反杀前沿过度工程的鲜活案例！）**。
  3. `dex_pusht`（非抓握接触式推 T 块）：10 行基线 `27.5` → **112 行纯代码 Oracle 发明 4 圆盘无遮挡接触库 + Lyapunov 接触 MPC，在 `±165°` 倒置 OOD 上斩获 `80.8` OOD / `88.1` NH-Score**！
  4. `dex_bimanual_handover`（双臂动态接取、交接与倒角柔顺插孔）：14 行死算坐标基线在 OOD 卡死孔沿（`88.9 ID → 45.0 OOD`）→ 倒角接触力导纳柔顺搜索提升至 **`95.2` OOD / `96.3` NH-Score**！

---

## 30 秒上手刷榜

```bash
pip install -e ".[dev]"
nanoheuristic suite --dir nanoheuristic/solutions/baseline --tier nano_baseline --track all
cp -r nanoheuristic/solutions/baseline nanoheuristic/solutions/my_solver
nanoheuristic diagnose --task dex_pusht --solution nanoheuristic/solutions/my_solver/dex_pusht.py --with-kit
```

如使用本项目，请务必优先引用 **Jiayi Weng (`@trinkle23897`)** 的 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/)（[`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)），BibTeX 见英文主页 [`README.md`](README.md) 与 [`CITATION.cff`](CITATION.cff)。
