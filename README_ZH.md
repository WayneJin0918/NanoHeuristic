<div align="center">

<h1>NanoHeuristic</h1>
<h3>用 KB 级纯数学与物理代码正面击败真实训练的 PyTorch 神经网络<br/><sub>12 项「纯代码 vs. 神经网络」真实竞技场 · 7 个 3D MuJoCo 全身人形/猎豹/灵巧手 · 3 大真实视觉数据集 · 真实 7.6 万参数神经网络优化器发现与 19.4 万参数残差卷积 Hex 对决 · 零反向传播</sub></h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/致敬与灵感-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/上游仓库-Trinkle23897%2Fbeating--neural--nets-111827?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="benchmarks/v42_oracle_duel.json"><img src="https://img.shields.io/badge/对决真实%20PyTorch%20神经网络-12%2F12%20全胜%20(%2B31.0%20OOD)-10B981?style=flat-square" alt="12/12 Wins" /></a>
  <a href="nanoheuristic/solutions/oracle"><img src="https://img.shields.io/badge/纯代码平均体积-3.9%20KB%20(浓缩%20146x!)-38BDF8?style=flat-square" alt="3.9 KB" /></a>
  <a href="nanoheuristic/solutions/baseline"><img src="https://img.shields.io/badge/v0%20极简种子代码-平均仅%20232%20Bytes-F59E0B?style=flat-square" alt="232 Bytes" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Docs-English-1A73E8?style=flat-square" alt="English" /></a>
</p>

<br />

<img src="assets/nanoheuristic_10s_hero.gif" alt="NanoHeuristic" width="94%" />

</div>

<br />

## 核心理念：回归 Heuristic Learning 的真实灵魂（致敬 Jiayi Weng `@trinkle23897`）

在**梯度学习（Gradient Learning）**中，人类固定神经网络结构 $f_\theta(x)$，靠反向传播更新数十万个黑盒浮点权重；而在 **Jiayi Weng（[`@trinkle23897`](https://github.com/Trinkle23897)）** 于 [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/)（[`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)）中揭示的**启发式学习（Heuristic Learning, HL）**里，**每一次“梯度更新”都是智能体审视失败残差后对可执行代码的直接重写**（全程 `0` 神经网络、`0` 梯度反传）。

**NanoHeuristic 2.0** 彻底剔除一切人造玩具任务，在 H200 上训练出 **12 个真实的 PyTorch 神经网络对手**，让 `232 Bytes` 起步的纯代码经历三代算法演化（`v0_seed [232 B]` → `v1_evolved [1.4 KB]` → `v2_oracle [3.9 KB]`）与真实神经网络正面交锋：
1. **`robotics`（7 大真实 3D MuJoCo 全身与灵巧手物理场 vs `[256, 256]` PyTorch 策略网络）**：17 自由度 3D 全身人形机器人 `Humanoid-v5`（含 25N 3D 躯干推搡抗扰！）、`HalfCheetah-v5` 300ms 高频奔跑、`Walker2d-v5` 足底几何间隙双足跑、28-DoF 灵巧手扭锁开门、26-DoF 挥锤敲钉、30-DoF 五指抓球与 20-DoF OpenAI Dactyl `92 通道触觉魔方`。
2. **`vision`（3 大真实 TorchVision 图像集 vs 从头训练的 PyTorch 卷积网络）**：真实 `CIFAR-10` 自然图像（`Coates-ZCA 6×6 白化块 + HOG + 类共现二次复核` vs `25.6 万参数 ConvNet`）、真实 `Fashion-MNIST`（`边框光照平面剥离 + 4×4 伪逆卷积核` vs `42.2 万参数 ConvNet`）、真实 `Omniglot` 世界文字 20 选 1 单样本识别（`二阶矩去斜切 + 欧氏距离场 Chamfer` vs `11.2 万参数原型网络`）。
3. **`discovery`（2 大真实算法发现场 vs 神经网络求解器）**：`train_real_mlp`（**仅 `1.8 KB` 的 `Muon Newton-Schulz 矩阵正交化 + MAD 尖刺门控 Lion` 真实训练一个 `76,330` 参数的 Fashion-MNIST 神经网络，收敛精度与抗噪鲁棒性双双超越 `AdamW`**！）与 `hex_vs_convnet`（基尔霍夫等效电路 + 虚拟双桥 Alpha-Beta 正面执黑白双杀 **`193,618` 参数残差卷积网络 `HexConvNet`**！）。

---

## 12 项「纯代码 vs. 真实 PyTorch 神经网络」对决总榜（`Clean ID / Shifted OOD [体积]`）

| 赛道 | 真实竞技场 | 真实 PyTorch 神经网络对手（权重体积） | `v0_seed` (`232 B`) | `v1_evolved` (`1.4 KB`) | `v2_oracle` (`3.9 KB`, `0-NN`) | PyTorch NN (`ID / OOD`) | 盲测优势 &amp; 压缩比 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`robotics`** | `humanoid_run` | 17-DoF 3D `Humanoid-v5` MLP (`626 KB`) | 7.4 / 7.3 `[214B]` | 65.2 / 71.9 `[2.1KB]` | **99.9 / 79.8** `[3.2KB]` | 38.5 / 17.3 | **+62.5 胜** (`197×`) |
| **`robotics`** | `cheetah_sprint` | `HalfCheetah-v5` `[256,256]` (`284 KB`) | 11.2 / 4.6 `[196B]` | 10.4 / 4.9 `[1.0KB]` | **86.1 / 76.9** `[4.4KB]` | 68.8 / 36.2 | **+40.7 胜** (`64×`) |
| **`robotics`** | `walker_biped` | `Walker2d-v5` `[256,256]` (`284 KB`) | 2.4 / 2.5 `[210B]` | 24.3 / 23.5 `[1.7KB]` | **99.6 / 86.3** `[2.6KB]` | 88.9 / 72.4 | **+13.9 胜** (`109×`) |
| **`robotics`** | `adroit_door` | 28-DoF ShadowHand MLP (`328 KB`) | 10.3 / 11.0 `[310B]` | 90.7 / 81.5 `[3.0KB]` | **95.8 / 92.6** `[5.1KB]` | 79.3 / 61.2 | **+31.4 胜** (`64×`) |
| **`robotics`** | `adroit_hammer` | 26-DoF ShadowHand MLP (`333 KB`) | 5.6 / 6.6 `[301B]` | 96.0 / 96.4 `[1.9KB]` | **97.9 / 97.8** `[4.9KB]` | 95.5 / 87.3 | **+10.5 胜** (`69×`) |
| **`robotics`** | `adroit_relocate` | 30-DoF ShadowHand MLP (`330 KB`) | 14.0 / 17.5 `[282B]` | **97.1 / 97.2** `[2.0KB]` | **97.1 / 94.4** `[3.5KB]` | 74.3 / 57.3 | **+37.2 胜** (`94×`) |
| **`robotics`** | `dactyl_tactile` | 20-DoF + 92 触觉垫 MLP (`448 KB`) | 8.6 / 15.9 `[181B]` | 64.8 / 62.3 `[1.1KB]` | **89.8 / 77.5** `[4.7KB]` | 64.1 / 34.2 | **+43.3 胜** (`96×`) |
| **`vision`** | `cifar10_real` | 4 层 BN-ConvNet (`1.00 MB`) | 29.5 / 23.9 `[268B]` | 54.5 / 37.8 `[350B]` | 61.0 / **48.8** `[4.9KB]` | **73.5** / 37.8 | **+11.0 胜** (`206×`) |
| **`vision`** | `fmnist_real` | LeNet-BN ConvNet (`1.65 MB`) | 66.9 / 67.4 `[268B]` | 81.6 / 72.6 `[350B]` | **85.5 / 83.6** `[4.4KB]` | **85.9** / 50.4 | **+33.2 胜** (`372×`) |
| **`vision`** | `omniglot_real` | 4 层原型卷积网络 (`437 KB`) | 26.6 / 21.5 `[234B]` | 79.3 / 53.1 `[312B]` | **88.6 / 69.1** `[2.9KB]` | 80.8 / 37.8 | **+31.4 胜** (`150×`) |
| **`discovery`** | `train_real_mlp` | `AdamW` 训练真实 7.6 万参数 MLP (`298 KB`) | 76.3 / 39.2 `[101B]` | 79.2 / **80.0** `[1.0KB]` | **79.4 / 80.0** `[1.8KB]` | 78.8 / 74.6 | **+5.4 胜** (`164×`) |
| **`discovery`** | `hex_vs_convnet` | 4 层残差 `HexConvNet` (`756 KB`) | 0.0 / 0.0 `[217B]` | 43.8 / 40.0 `[1.7KB]` | **62.5 / 100.0** `[4.9KB]` | 50.0 / 50.0 | **+50.0 胜** (`156×`) |
| **ALL 12** | **12 场全域均值** | **真实 PyTorch 神经网络 (`578 KB`)** | 21.6 / 18.1 `[232B]` | 65.6 / 60.1 `[1.4KB]` | **86.9 / 82.2** `[3.9KB]` | 73.2 / 51.4 | **12/12 全胜 (`146×`)** |
