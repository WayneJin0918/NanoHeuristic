<div align="center">

<h1>NanoHeuristic</h1>
<h3>Beating Trained PyTorch Neural Networks with Kilobyte-Scale Pure Code<br/><sub>16 Real Grand-Slam Arenas · 9 Real-3D MuJoCo Robots, Arms &amp; Hands · 3 Real Vision Datasets · Defeating Causal GPT, Fourier FNO-1D, AdamW &amp; Residual ConvNet · Zero Backprop</sub></h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/Inspired%20by-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/Upstream-Trinkle23897%2Fbeating--neural--nets-111827?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="benchmarks/v52_oracle_grandslam.json"><img src="https://img.shields.io/badge/Vs%20PyTorch%20Neural%20Nets-16%2F16%20Wins%20(%2B36.1%20OOD)-10B981?style=flat-square" alt="16/16 Wins vs PyTorch NNs" /></a>
  <a href="nanoheuristic/solutions/oracle"><img src="https://img.shields.io/badge/Pure--Code%20Size-3.7%20KB%20Avg%20(167x%20Smaller!)-38BDF8?style=flat-square" alt="Pure Code Size" /></a>
  <a href="README_ZH.md"><img src="https://img.shields.io/badge/文档-中文-1A73E8?style=flat-square" alt="中文文档" /></a>
</p>

<br />

<img src="assets/nanoheuristic_10s_hero.gif" alt="NanoHeuristic" width="94%" />

</div>

<br />

## Why NanoHeuristic? (Tribute to Jiayi Weng `@trinkle23897`)

In **Gradient Learning**, you freeze a neural architecture $f_\theta(x)$ and update hundreds of thousands of opaque float32 weights via backpropagation. In **Heuristic Learning** — pioneered by **Jiayi Weng ([`@trinkle23897`](https://github.com/Trinkle23897))** in [*Learning Beyond Gradients*](https://trinkle23897.github.io/learning-beyond-gradients/) and [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ([`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)) — **every update mutates executable mathematical and physical code directly** (`0` neural networks, `0` autograd/backprop).

**NanoHeuristic 2.0 (16-Arena Grand Slam)** pits **kilobyte-scale pure Python code (`v0 262 B` → `v1 1.2 KB` → `v2 3.7 KB`)** head-to-head against **16 REAL PyTorch Neural Networks trained on NVIDIA H200 across 8 major deep learning architecture families** (`Visuomotor MLPs`, `Goal-Conditioned RL`, `Actor-Critics`, `2D BN-ConvNets`, `Metric ProtoNets`, `AlphaGo Residual ConvNets`, `AdamW`, **`356K-Param Causal Self-Attention GPT`**, and **`279K-Param Fourier Neural Operators FNO-1D`**):
- **`robotics` (9 Real-3D MuJoCo Embodied Arenas vs `[256, 256]` PyTorch Policies)**: 9-DoF 3D Franka Emika Panda 3-Appliance Household Kitchen (`Microwave` + `Kettle` + `Overhead Sliding Cabinet`), 8-DoF 3D Quadruped Walled-Labyrinth U-Maze (`AntMaze_UMazeDense-v5`), 17-DoF 3D `Humanoid-v5` sprinting under 25N 3D torso shoves, `HalfCheetah-v5`, `Walker2d-v5`, 28-DoF ShadowHand `Door`, 26-DoF `Hammer`, 30-DoF `Relocate`, and 20-DoF OpenAI Dactyl `92-Tactile Cube`.
- **`vision` (3 Real TorchVision Datasets vs Trained PyTorch ConvNets)**: Real `CIFAR-10` (`Coates-ZCA 6×6 + HOG + Jiayi Co-Occurrence Second-Look` vs `256K ConvNet`), Real `Fashion-MNIST` (`Illumination-Plane Removal + 4×4 Pinverse` vs `422K ConvNet`), and Real `Omniglot` 20-way 1-shot world alphabets (`Moment-Deskewed Chamfer` vs `112K ProtoConvNet`).
- **`discovery` (4 Frontier AI & Physics Solvers vs Neural Architectures)**:
  - `code_vs_gpt`: `2.6 KB` **Variable-Order Kneser-Ney PPM Suffix Trie + Live 64-Byte Copy-Pointer + 4-Space Python Indent Automaton** defeating a **`355,584`-parameter H200 Causal Self-Attention `GPT` Transformer** on real Python next-byte prediction (`55.1% ID / 46.4% OOD` vs `GPT 42.1% / 27.9%`, **`525×` smaller**)!
  - `pde_vs_fno`: `1.3 KB` **2/3-Dealiased Integrating-Factor Spectral RK4** defeating a **`278,793`-parameter H200 1D Fourier Neural Operator (`FNO-1D`)** on High-Reynolds Nonlinear Burgers Shockwaves (`100.0 ID / 99.5 OOD` vs `FNO 97.2 / 34.5`, **`850×` smaller**)!
  - `train_real_mlp`: `1.8 KB` **`Muon` Newton-Schulz Orthogonalization + MAD Spike-Gated `Lion`** training a real **`76,330`-parameter Fashion-MNIST Neural Network** better than `AdamW` (`79.4% / 80.0%` vs `78.8% / 74.6%`)!
  - `hex_vs_convnet`: `4.9 KB` **Kirchhoff Circuit + Two-Bridge Alpha-Beta** defeating a **`193,618`-parameter Residual `HexConvNet`** (`100%` OOD win rate)!

---

## 16-Arena Grand-Slam Duel Leaderboard (`Pure Code` vs `Trained PyTorch Neural Net`)

| Track | Arena | Trained PyTorch Neural Net (`Weights`) | `v0_seed` (`262B`) | `v1_evolved` (`1.2KB`) | `v2_oracle` (`3.7KB`, `0-NN`) | PyTorch NN (`ID / OOD`) | OOD Margin & Size |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`robotics`** | `franka_kitchen` | 9-DoF 3D Panda MLP (`329 KB`) | 1.5 / 1.5 `[291B]` | 5.4 / 4.7 `[1.3KB]` | **87.5 / 66.1** `[4.9KB]` | 41.2 / 9.7 | **+56.4 WIN** (`68×`) |
| **`robotics`** | `ant_maze_nav` | 3D AntMaze Goal-MLP (`378 KB`) | 25.2 / 15.4 `[212B]` | 77.9 / 24.3 `[544B]` | **95.6 / 92.8** `[3.5KB]` | 73.8 / 25.7 | **+67.1 WIN** (`108×`) |
| **`robotics`** | `humanoid_run` | 17-DoF 3D Humanoid MLP (`626 KB`) | 7.4 / 7.3 `[214B]` | 65.2 / 71.9 `[2.1KB]` | **99.9 / 79.8** `[3.2KB]` | 38.5 / 17.3 | **+62.5 WIN** (`197×`) |
| **`robotics`** | `cheetah_sprint` | HalfCheetah-v5 MLP (`284 KB`) | 11.2 / 4.6 `[196B]` | 10.4 / 4.9 `[1.0KB]` | **86.1 / 76.9** `[4.4KB]` | 68.8 / 36.2 | **+40.7 WIN** (`64×`) |
| **`robotics`** | `walker_biped` | Walker2d-v5 MLP (`284 KB`) | 2.3 / 2.5 `[210B]` | 24.3 / 23.5 `[1.7KB]` | **99.6 / 86.3** `[2.6KB]` | 88.9 / 72.4 | **+13.9 WIN** (`109×`) |
| **`robotics`** | `adroit_door` | 28-DoF ShadowHand MLP (`328 KB`) | 10.3 / 11.0 `[310B]` | 90.7 / 81.5 `[3.0KB]` | **95.8 / 92.6** `[5.1KB]` | 79.3 / 61.2 | **+31.4 WIN** (`64×`) |
| **`robotics`** | `adroit_hammer` | 26-DoF ShadowHand MLP (`333 KB`) | 5.6 / 6.6 `[301B]` | 96.0 / 96.4 `[1.9KB]` | **97.9 / 97.8** `[4.9KB]` | 95.5 / 87.3 | **+10.5 WIN** (`69×`) |
| **`robotics`** | `adroit_relocate` | 30-DoF ShadowHand MLP (`330 KB`) | 14.0 / 17.5 `[282B]` | 97.1 / 97.2 `[2.0KB]` | **97.1 / 94.4** `[3.5KB]` | 74.3 / 57.3 | **+37.2 WIN** (`94×`) |
| **`robotics`** | `dactyl_tactile` | 20-DoF + 92-Touch MLP (`448 KB`) | 8.6 / 15.9 `[181B]` | 64.8 / 62.3 `[1.1KB]` | **89.8 / 77.5** `[4.7KB]` | 64.1 / 34.2 | **+43.2 WIN** (`96×`) |
| **`vision`** | `cifar10_real` | 4-Layer BN-ConvNet (`1.00 MB`) | 29.5 / 23.9 `[268B]` | 54.5 / 37.8 `[350B]` | **61.0 / 48.8** `[4.9KB]` | 73.5 / 37.8 | **+11.0 WIN** (`206×`) |
| **`vision`** | `fmnist_real` | LeNet-BN ConvNet (`1.65 MB`) | 66.9 / 67.4 `[268B]` | 81.6 / 72.6 `[350B]` | **85.5 / 83.6** `[4.4KB]` | 85.9 / 50.4 | **+33.2 WIN** (`372×`) |
| **`vision`** | `omniglot_real` | 4-Block ProtoConvNet (`437 KB`) | 26.6 / 21.5 `[234B]` | 79.2 / 53.1 `[312B]` | **88.6 / 69.1** `[2.9KB]` | 80.8 / 37.8 | **+31.4 WIN** (`150×`) |
| **`discovery`** | `code_vs_gpt` | 2-Layer Causal `GPT` (`1.39 MB`) | 35.5 / 25.7 `[384B]` | 51.7 / 34.0 `[467B]` | **55.1 / 46.4** `[2.6KB]` | 42.1 / 27.9 | **+18.5 WIN** (`525×`) |
| **`discovery`** | `pde_vs_fno` | 3-Block Fourier `FNO-1D` (`1.09 MB`) | 87.5 / 5.1 `[521B]` | 80.1 / 58.2 `[805B]` | **100.0 / 99.5** `[1.3KB]` | 97.2 / 34.5 | **+65.0 WIN** (`850×`) |
| **`discovery`** | `train_real_mlp` | `AdamW` on Real 76K MLP (`298 KB`) | 76.3 / 39.1 `[101B]` | 79.2 / 80.0 `[1.0KB]` | **79.4 / 80.0** `[1.8KB]` | 78.8 / 74.6 | **+5.4 WIN** (`164×`) |
| **`discovery`** | `hex_vs_convnet` | 4-Layer Residual `HexConvNet` (`756 KB`) | 0.0 / 0.0 `[217B]` | 43.8 / 40.0 `[1.7KB]` | **62.5 / 100.0** `[4.9KB]` | 50.0 / 50.0 | **+50.0 WIN** (`156×`) |
| **ALL 16** | **16-Arena Mean** | **H200 PyTorch Opponents (`622 KB`)** | 25.5 / 16.6 `[262B]` | 62.6 / 52.6 `[1.2KB]` | **86.3 / 80.7** `[3.7KB]` | 70.8 / 44.6 | **16/16 WINS (`167×`)** |

---

## Quickstart: Duel Against All 16 Real Neural Networks

```bash
pip install -e ".[dev]"

# Duel all 16 pure-code solutions directly against the H200-trained PyTorch Neural Networks
OMP_NUM_THREADS=8 nanoheuristic suite --dir nanoheuristic/solutions/oracle --tier v2_oracle

# Inspect ID-only residual failure slices & derivative-free coordinate AutoTuner
nanoheuristic diagnose --task code_vs_gpt --solution nanoheuristic/solutions/baseline/code_vs_gpt.py --with-kit
nanoheuristic autotune --task pde_vs_fno --solution nanoheuristic/solutions/small_harness/pde_vs_fno.py

# Render a real 3D MuJoCo Split-Screen Duel: Trained PyTorch Neural Policy (Left) vs Pure Code (Right)!
MUJOCO_GL=egl nanoheuristic render --task franka_kitchen --solution nanoheuristic/solutions/oracle/franka_kitchen.py --vs-nn --ood --out assets/demos/franka_kitchen_duel.mp4
MUJOCO_GL=egl nanoheuristic render --task ant_maze_nav --solution nanoheuristic/solutions/oracle/ant_maze_nav.py --vs-nn --ood --out assets/demos/ant_maze_nav_duel.mp4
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
