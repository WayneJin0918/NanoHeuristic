<div align="center">

<h1>NanoHeuristic</h1>
<h3>Beating Trained PyTorch Neural Networks with Kilobyte-Scale Pure Code<br/><sub>12 Real Code-vs-Neural-Net Arenas · 7 Real-3D MuJoCo Robots &amp; Hands · 3 Real Vision Datasets · Real 76K-Param MLP Optimizer &amp; 194K-Param ConvNet Hex · Zero Backprop</sub></h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/Inspired%20by-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/Upstream-Trinkle23897%2Fbeating--neural--nets-111827?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="benchmarks/v42_oracle_duel.json"><img src="https://img.shields.io/badge/Vs%20PyTorch%20Neural%20Nets-12%2F12%20Wins%20(%2B31.0%20OOD)-10B981?style=flat-square" alt="12/12 Wins vs PyTorch NNs" /></a>
  <a href="nanoheuristic/solutions/oracle"><img src="https://img.shields.io/badge/Pure--Code%20Size-3.9%20KB%20Avg%20(145x%20Smaller!)-38BDF8?style=flat-square" alt="3.9 KB Avg" /></a>
  <a href="nanoheuristic/solutions/baseline"><img src="https://img.shields.io/badge/v0%20Seed%20Starters-232%20Bytes%20Avg-F59E0B?style=flat-square" alt="232 Bytes Seed" /></a>
  <a href="README_ZH.md"><img src="https://img.shields.io/badge/文档-中文-1A73E8?style=flat-square" alt="中文文档" /></a>
</p>

<br />

<img src="assets/nanoheuristic_10s_hero.gif" alt="NanoHeuristic" width="94%" />

</div>

<br />

## Why NanoHeuristic? (Tribute to Jiayi Weng `@trinkle23897`)

In **Gradient Learning**, you freeze a neural network $f_\theta(x)$ and update hundreds of thousands of opaque weights via backpropagation. In **Heuristic Learning** — pioneered by **Jiayi Weng ([`@trinkle23897`](https://github.com/Trinkle23897))** in [*Learning Beyond Gradients*](https://trinkle23897.github.io/learning-beyond-gradients/) and [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ([`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)) — **every update mutates executable mathematical code directly** (`0` neural networks, `0` autograd/backprop).

**NanoHeuristic 2.0** eliminates every synthetic toy puzzle and pits **kilobyte-scale pure Python code (`v0 232 B` → `v1 1.4 KB` → `v2 3.9 KB`)** head-to-head against **12 REAL PyTorch Neural Networks trained on NVIDIA H200**:
- **`robotics` (7 Real-3D MuJoCo Embodied Arenas vs `[256, 256]` PyTorch Neural Policies)**: 17-DoF 3D `Humanoid-v5` sprinting under 25N 3D torso shoves, `HalfCheetah-v5` 300ms bounding gallop, `Walker2d-v5` kinematic heel-clearance runner, 28-DoF ShadowHand `Door`, 26-DoF `Hammer`, 30-DoF `Relocate`, and 20-DoF OpenAI Dactyl `92-Tactile Cube`.
- **`vision` (3 Real TorchVision Datasets vs Trained PyTorch ConvNets)**: Real `CIFAR-10` natural photos (`Coates-ZCA 6×6 + HOG + Jiayi Co-Occurrence Second-Look` vs `256K-param ConvNet`), Real `Fashion-MNIST` (`Illumination-Plane Removal + 4×4 Pinverse Patches` vs `422K-param ConvNet`), and Real `Omniglot` 20-way 1-shot world alphabets (`Moment-Deskewed Chamfer` vs `112K-param Prototypical ConvNet`).
- **`discovery` (2 Algorithmic Discovery Arenas vs Neural Solvers)**: `train_real_mlp` (**1.0–1.8 KB `Muon Newton-Schulz + MAD Spike-Gated Lion` literally training a REAL `76,330`-parameter Neural Network on REAL `Fashion-MNIST` faster & more robustly than `AdamW`**!) and `hex_vs_convnet` (pure Kirchhoff two-distance + bridge search playing Black & White against a **real `193,618`-parameter Residual `HexConvNet`**!).

---

## 12-Arena Head-to-Head Duel Leaderboard (`Pure Code` vs `Trained PyTorch Neural Net`)

| Track | Arena | Trained PyTorch Neural Net (`Weights`) | `v0_seed` (`232 B`) | `v1_evolved` (`1.4 KB`) | `v2_oracle` (`3.9 KB`, `0-NN`) | PyTorch NN (`ID / OOD`) | OOD Margin &amp; Size |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`robotics`** | `humanoid_run` | 17-DoF 3D `Humanoid-v5` MLP (`626 KB`) | 7.4 / 7.3 `[214B]` | 65.2 / 71.9 `[2.1KB]` | **99.9 / 79.8** `[3.2KB]` | 38.5 / 17.3 | **+62.5 WIN** (`197×`) |
| **`robotics`** | `cheetah_sprint` | `HalfCheetah-v5` `[256,256]` (`284 KB`) | 11.2 / 4.6 `[196B]` | 10.4 / 4.9 `[1.0KB]` | **86.1 / 76.9** `[4.4KB]` | 68.8 / 36.2 | **+40.7 WIN** (`64×`) |
| **`robotics`** | `walker_biped` | `Walker2d-v5` `[256,256]` (`284 KB`) | 2.4 / 2.5 `[210B]` | 24.3 / 23.5 `[1.7KB]` | **99.6 / 86.3** `[2.6KB]` | 88.9 / 72.4 | **+13.9 WIN** (`109×`) |
| **`robotics`** | `adroit_door` | 28-DoF ShadowHand MLP (`328 KB`) | 10.3 / 11.0 `[310B]` | 90.7 / 81.5 `[3.0KB]` | **95.8 / 92.6** `[5.1KB]` | 79.3 / 61.2 | **+31.4 WIN** (`64×`) |
| **`robotics`** | `adroit_hammer` | 26-DoF ShadowHand MLP (`333 KB`) | 5.6 / 6.6 `[301B]` | 96.0 / 96.4 `[1.9KB]` | **97.9 / 97.8** `[4.9KB]` | 95.5 / 87.3 | **+10.5 WIN** (`69×`) |
| **`robotics`** | `adroit_relocate` | 30-DoF ShadowHand MLP (`330 KB`) | 14.0 / 17.5 `[282B]` | **97.1 / 97.2** `[2.0KB]` | **97.1 / 94.4** `[3.5KB]` | 74.3 / 57.3 | **+37.2 WIN** (`94×`) |
| **`robotics`** | `dactyl_tactile` | 20-DoF + 92-Touch MLP (`448 KB`) | 8.6 / 15.9 `[181B]` | 64.8 / 62.3 `[1.1KB]` | **89.8 / 77.5** `[4.7KB]` | 64.1 / 34.2 | **+43.3 WIN** (`96×`) |
| **`vision`** | `cifar10_real` | 4-Layer BN-ConvNet (`1.00 MB`) | 29.5 / 23.9 `[268B]` | 54.5 / 37.8 `[350B]` | 61.0 / **48.8** `[4.9KB]` | **73.5** / 37.8 | **+11.0 WIN** (`206×`) |
| **`vision`** | `fmnist_real` | LeNet-BN ConvNet (`1.65 MB`) | 66.9 / 67.4 `[268B]` | 81.6 / 72.6 `[350B]` | **85.5 / 83.6** `[4.4KB]` | **85.9** / 50.4 | **+33.2 WIN** (`372×`) |
| **`vision`** | `omniglot_real` | 4-Block ProtoConvNet (`437 KB`) | 26.6 / 21.5 `[234B]` | 79.3 / 53.1 `[312B]` | **88.6 / 69.1** `[2.9KB]` | 80.8 / 37.8 | **+31.4 WIN** (`150×`) |
| **`discovery`** | `train_real_mlp` | `AdamW` on Real 76K-Param MLP (`298 KB`) | 76.3 / 39.2 `[101B]` | 79.2 / **80.0** `[1.0KB]` | **79.4 / 80.0** `[1.8KB]` | 78.8 / 74.6 | **+5.4 WIN** (`164×`) |
| **`discovery`** | `hex_vs_convnet` | 4-Layer Residual `HexConvNet` (`756 KB`) | 0.0 / 0.0 `[217B]` | 43.8 / 40.0 `[1.7KB]` | **62.5 / 100.0** `[4.9KB]` | 50.0 / 50.0 | **+50.0 WIN** (`156×`) |
| **ALL 12** | **12-Arena Mean** | **Real PyTorch Neural Opponents (`578 KB`)** | 21.6 / 18.1 `[232B]` | 65.6 / 60.1 `[1.4KB]` | **86.9 / 82.2** `[3.9KB]` | 73.2 / 51.4 | **12/12 WINS (`146×`)** |

---

## Duel Against Real Neural Networks in 30 Seconds

```bash
pip install -e ".[dev]"

# Duel all 12 pure-code solutions directly against the trained PyTorch Neural Networks
OMP_NUM_THREADS=8 nanoheuristic suite --dir nanoheuristic/solutions/oracle --tier v2_oracle

# Inspect ID-only residual failure slices & derivative-free coordinate AutoTuner
nanoheuristic diagnose --task train_real_mlp --solution nanoheuristic/solutions/baseline/train_real_mlp.py --with-kit
nanoheuristic autotune --task train_real_mlp --solution nanoheuristic/solutions/small_harness/train_real_mlp.py

# Render a real 3D MuJoCo Split-Screen Duel: Trained PyTorch Neural Policy (Left) vs Pure Code (Right)!
MUJOCO_GL=egl nanoheuristic render --task humanoid_run --solution nanoheuristic/solutions/oracle/humanoid_run.py --vs-nn --ood --out assets/demos/humanoid_run_duel.mp4
```

## Citation

```bibtex
@misc{weng2026beating_neural_networks_with_code,
  title        = {{Beating Neural Nets with Code}},
  author       = {Weng, Jiayi},
  year         = {2026},
  month        = dec,
  howpublished = {\url{https://trinkle23897.github.io/beating-neural-nets/}},
  note         = {GitHub: \url{https://github.com/Trinkle23897/beating-neural-nets}}
}
```
