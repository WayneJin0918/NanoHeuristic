<div align="center">

<h1>MiniHeuristic</h1>
<h3>启发式学习（Heuristic Learning）的评估协议、无梯度优化与小模型平权实验平台</h3>

<p>
  <a href="index.html"><img src="https://img.shields.io/badge/博客与交互%20Demo-在线体验-1A73E8?style=flat-square" alt="Blog & Demo" /></a>
  <a href="docs/REFLECTIONS.md"><img src="https://img.shields.io/badge/实证反思-5%20档对照%20×%204%20领域-1F9D55?style=flat-square" alt="Findings" /></a>
  <a href="docs/SUBMISSION_RULES.md"><img src="https://img.shields.io/badge/H--Eval-ID%20%2B%20盲测%20OOD%20%2B%20AST%20锁-6F42C1?style=flat-square" alt="H-Eval" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/README-English-202124?style=flat-square" alt="English" /></a>
</p>

</div>

---

## 项目动机

受 **Jiayi Weng (`@trinkle23897`)** 的 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) 启发（前沿 Coding Agent 仅用纯代码、零神经网络、零梯度下降就在 ImageNet、Atari/MuJoCo 与 19×19 围棋上击败神经网络），**MiniHeuristic** 围绕三个核心科学问题展开系统设计与实证研究：

1. **下游任务的 Heuristic Learning 应该如何评估（`H-Eval`）？**
   只看开发集标量分数极易被颜色捷径、随机种子过拟合或查表作弊（Goodhart）击穿。我们设计了 5 维 CPU 秒级评测协议 **`H-Eval`**：**盲测 OOD 泛化权重（45%）高于 ID 开发集（35%）**，叠加 **AST `IntegrityGuard` 强门控**（零神经网络、零梯度下降、零运行时 LLM/IO、反查表锁）、**推理速度（10%）** 与 **代码简约度/SLOC（10%）**。
2. **Heuristic Learning 应该如何优化？**
   严格遵守 `--id-only` 优化锁，系统对比纯标量反馈、文本诊断提示（`Harness v1`）、**结构-参数分离（`Harness v2`：可验证纯代码原语库 + 无梯度 `AutoTuner`）** 以及最高档 **Oracle (`Gemini Neon XHigh`)**。
3. **如何让小模型逼近最先进模型的 Heuristic Learning 水平？**
   实测发现了反直觉的 **“文本提示悖论”**（仅给 `Flash-Lite` 文本提示反而使 MH-Score 从 `36.87` 跌至 `32.65`），并证明 **可验证原语库 + 无梯度 `AutoTuner`** 可将小模型拉升至 **`80.88`**，一举抹平与最高档 Oracle（`90.35`）之间 **84.2%** 的鸿沟！同时暴露了剩余的 **+17.5 OOD 差距**——前沿模型真正不可替代的是发明**运行时自适应与严格不变性机制**（在线 RLS 系统辨识、因子化核岭回归、多跳充电中继 Beam Search）。

---

## 核心实测榜单（严格 ID-Only 优化 + 隐藏 OOD 盲测）

| 档位 | 模型与优化脚手架 | Mean ID | **盲测 OOD** | 泛化落差 | 平均 SLOC | **Mean MH-Score** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`baseline_naive`** | 手写入门基线 | 18.57 | 8.82 | +9.75 | 20.8 | **30.47** |
| **`small_raw`** | `Flash-Lite`（仅 ID 标量反馈） | 30.63 | 13.66 | +16.97 | 36.5 | **36.87** |
| **`small_harness_v1`** | `Flash-Lite` + 文本提示（负结果） | 22.37 | 11.24 | +11.13 | 63.8 | **32.65** |
| **`small_harness_v2`** | **可验证原语库 + 无梯度 `AutoTuner`** | **91.26** | **66.14** | **+25.12** | **41.0** | **80.88** |
| **`oracle_xhigh`** | **最高档 Oracle (`Gemini Neon XHigh`)** | **95.57** | **83.64** | **+11.93** | **114.5** | **90.35** |

完整分析请阅读 **[`docs/REFLECTIONS.md`](docs/REFLECTIONS.md)**，社区贡献规则见 **[`docs/SUBMISSION_RULES.md`](docs/SUBMISSION_RULES.md)** 与 **[`docs/ROADMAP.md`](docs/ROADMAP.md)**。
