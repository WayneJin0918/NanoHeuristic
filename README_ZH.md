<div align="center">

<img src="assets/readme/banner.png" alt="NanoHeuristic" width="100%" />

<h3>几 KB 可读代码，对决训练好的神经网络。</h3>

<p>
  <a href="https://waynejin0918.github.io/NanoHeuristic/"><b>项目主页</b></a>
  &nbsp;·&nbsp;
  <a href="https://waynejin0918.github.io/NanoHeuristic/demo.html"><b>交互实验室</b></a>
  &nbsp;·&nbsp;
  <a href="docs/HLI_CHARTER.md"><b>HLI 评估协议</b></a>
  &nbsp;·&nbsp;
  <a href="README.md"><b>English</b></a>
</p>

<p>
  <img src="https://img.shields.io/badge/任务-16-225D8E?style=flat-square" alt="16 tasks" />
  <img src="https://img.shields.io/badge/领域-6-225D8E?style=flat-square" alt="6 domains" />
  <img src="https://img.shields.io/badge/神经网络基线-8_类-D95E34?style=flat-square" alt="8 families" />
  <img src="https://img.shields.io/badge/盲测胜场-16%2F16-225D8E?style=flat-square" alt="16/16" />
</p>

</div>

<br />

<p align="center">
  <img src="assets/nanoheuristic_10s_hero.gif" alt="NanoHeuristic" width="100%" />
</p>

NanoHeuristic 想回答一个问题：**数据分布一旦偏移，纯手写、可读的 Python 代码能比训练好的神经网络走多远？** 没有权重，没有反向传播。每个解法都是一个一分钟能读完的文件，在真实任务的分布偏移盲测集上，和真实训练的 PyTorch 模型正面对比。

特别致谢 **翁家翌**（[@trinkle23897](https://github.com/Trinkle23897)）的 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ——他的工作在运动控制与不少非控制任务中已经展示了纯代码战胜神经网络的潜力。**NanoHeuristic** 希望在此基础上搭起一个开放、防作弊的社区游乐场，邀请大家一起探索 heuristic learning 的更多可能、继续优化现有 case 或接入新领域。

## 六个领域，一个基准

<p align="center">
  <img src="assets/readme/domains.png" alt="六个领域" width="100%" />
</p>

| | 领域 | 任务 | 神经网络基线 |
| :-- | :-- | :-- | :-- |
| 01 | **视觉** | CIFAR-10 · Fashion-MNIST · Omniglot 单样本 | ConvNet · LeNet-BN · ProtoNet |
| 02 | **代码** | Python 源码逐字节预测 | 两层因果 GPT |
| 03 | **物理** | 高雷诺数 Burgers 激波 | FNO-1D |
| 04 | **优化器** | 训练 7.6 万参数 MLP | AdamW |
| 05 | **博弈** | 7×7 Hex | 残差策略-价值卷积网络 |
| 06 | **机器人** | 人形 · 双足 · 猎豹 · 四足迷宫 · Franka 厨房 · Adroit 开门 / 锤钉 / 搬运 · Dactyl | DAgger / 行为克隆 MLP |

每个任务都有同分布测试集和**盲测偏移测试集**（光照与传感器噪声、陌生书写者、粘性降低 10 倍、未见过的代码模块、梯度尖峰、侧向冲击、更硬的门锁、更重的负载……）。写代码和调参的过程中，代码完全接触不到盲测集。

## 结果速览

| | 平均程序大小 | 同分布 / 盲测 | 盲测胜神经网络 | HLI |
| :-- | :--: | :--: | :--: | :--: |
| `v0_seed` | 262 B | 25.5 / 16.6 | 1 / 16 | 36.5 · D |
| `v1_evolved` | 1.2 KB | 62.6 / 52.7 | 11 / 16 | 69.6 · A |
| **`v2_oracle`** | **3.7 KB** | **86.3 / 80.7** | **16 / 16** | **78.0 · S** |
| *PyTorch 神经网络* | *622 KB 权重* | *70.8 / 44.6* | — | *42.5 参照* |

差距最大的地方都出现在分布偏移下：28 行谱方法能贴住激波，FNO-1D 却出现振荡；复制指针能复用小 GPT 没见过的变量名；闭环控制器被侧向推了一把还能继续走。神经网络仍然更强的地方（比如干净的 CIFAR-10）表里也如实列出。

<details>
<summary><b>16 项任务完整榜单</b></summary>
<br />

| 领域 | 任务 | 网络权重 | 代码 | 代码 同分布 / 盲测 | 网络 同分布 / 盲测 | HLI |
| :-- | :-- | --: | --: | :--: | :--: | :--: |
| 机器人 | `franka_kitchen` | 329 KB | 4.9 KB | 87.5 / 66.1 | 41.2 / 9.7 | 72.9 A |
| 机器人 | `ant_maze_nav` | 378 KB | 3.5 KB | 95.6 / 92.8 | 73.8 / 25.7 | 83.1 S |
| 机器人 | `humanoid_run` | 626 KB | 3.2 KB | 99.9 / 79.8 | 38.5 / 17.3 | 80.9 S |
| 机器人 | `cheetah_sprint` | 284 KB | 4.4 KB | 86.1 / 76.9 | 68.8 / 36.2 | 75.7 A |
| 机器人 | `walker_biped` | 284 KB | 2.6 KB | 99.6 / 86.3 | 88.9 / 72.4 | 82.7 S |
| 机器人 | `adroit_door` | 328 KB | 5.1 KB | 95.8 / 92.6 | 79.3 / 61.2 | 80.5 S |
| 机器人 | `adroit_hammer` | 333 KB | 4.9 KB | 97.9 / 97.8 | 95.5 / 87.3 | 80.1 S |
| 机器人 | `adroit_relocate` | 330 KB | 3.5 KB | 97.1 / 94.4 | 74.3 / 57.3 | 83.9 S |
| 机器人 | `dactyl_tactile` | 448 KB | 4.7 KB | 89.8 / 77.5 | 64.1 / 34.2 | 75.5 A |
| 视觉 | `cifar10_real` | 1.00 MB | 4.9 KB | 61.0 / 48.8 | 73.5 / 37.8 | 61.2 B |
| 视觉 | `fmnist_real` | 1.65 MB | 4.4 KB | 85.5 / 83.6 | 85.9 / 50.4 | 77.1 A |
| 视觉 | `omniglot_real` | 437 KB | 2.9 KB | 88.6 / 69.1 | 80.8 / 37.8 | 77.5 A |
| 代码 | `code_vs_gpt` | 1.39 MB | 2.6 KB | 55.1 / 46.4 | 42.1 / 27.9 | 67.6 B |
| 物理 | `pde_vs_fno` | 1.09 MB | 1.3 KB | 100.0 / 99.5 | 97.2 / 34.5 | 93.3 SS |
| 优化器 | `train_real_mlp` | 298 KB | 1.8 KB | 79.4 / 80.0 | 78.8 / 74.6 | 78.7 S |
| 博弈 | `hex_vs_convnet` | 756 KB | 4.9 KB | 62.5 / 100.0 | 50.0 / 50.0 | 76.6 A |

数据来源：[`benchmarks/v62_oracle_hli.json`](benchmarks/v62_oracle_hli.json)
</details>

## 怎么打分

只看准确率，会鼓励 50 KB 的特判和无上限的暴力搜索。NanoHeuristic 用 **Heuristic Learning Index（HLI，0–100）** 给每个提交打分：

- **效果（55%）**：同分布与盲测得分（偏重盲测），以及相对神经网络基线的优势。
- **精简（25%）**：程序的字节数、zlib 压缩大小和语法树大小。
- **学习成本（20%）**：写出这段代码所用的 token、同分布评估次数和耗时。

提交必须通过三项检查，否则记零分：不引入神经网络 / 自动求导 / I/O 库；没有偷渡权重（字面量大小与字节熵检测）；SHA-256 账本证明从未接触盲测集。

<details>
<summary><b>公式</b></summary>
<br />

$$\text{HLI} = G_{\text{comp}} \times \left[ 0.55\,\mathcal{Q} + \min\!\left(1, \tfrac{\mathcal{Q}}{45}\right)\left(0.25\,\mathcal{P} + 0.20\,\mathcal{E}\right) \right]$$

每一项的定义见 [`docs/HLI_CHARTER.md`](docs/HLI_CHARTER.md)。
</details>

## 快速开始

```bash
pip install -e ".[dev]"

# 评测全部 16 个任务
OMP_NUM_THREADS=8 nanoheuristic suite --dir nanoheuristic/solutions/oracle --tier v2_oracle

# 单个程序对决它的神经网络基线
nanoheuristic eval --task pde_vs_fno --solution nanoheuristic/solutions/oracle/pde_vs_fno.py

# 只用同分布数据的可审计学习循环，并校验提交
nanoheuristic learn --task pde_vs_fno --solution nanoheuristic/solutions/small_harness/pde_vs_fno.py --rounds 2
nanoheuristic verify-submission benchmarks/v62_oracle_hli.json
```

用 `register_simple_task` 大约十行就能接入新任务，详见[评估协议](docs/HLI_CHARTER.md)。

## 参与贡献

最有价值的贡献是新任务：系统启发式（KV-Cache 淘汰、调度）、时间序列、表格数据偏移。仓库里有[提议新任务](.github/ISSUE_TEMPLATE/propose_task.md)和[提交启发式](.github/ISSUE_TEMPLATE/submit_heuristic.md)的 Issue 模板。

## 致谢

灵感来自翁家翌的 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/)（[仓库](https://github.com/Trinkle23897/beating-neural-nets)）。
