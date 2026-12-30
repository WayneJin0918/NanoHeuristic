# Empirical Notes: Why Kilobyte-Scale Pure Code Beats Trained Neural Networks

*Tribute to **Jiayi Weng ([`@trinkle23897`](https://github.com/Trinkle23897))**, [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ([`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)).*

## 1. Gradient Learning Memorizes Manifolds; Heuristic Learning Encodes Physical &amp; Spectral Invariants

Across all **12 Real Code-vs-Neural-Net Arenas** (`benchmarks/v42_oracle_duel.json`), H200-trained PyTorch Neural Networks (`73K–422K` float32 parameters, `578 KB` mean weight footprint) achieve **`73.19`** on clean ID distributions — and collapse to **`51.36`** (`-21.83` drop) under realistic physical and sensor shifts. Meanwhile, **`3.9 KB` of zero-gradient Python code (`146×` smaller)** achieves **`86.87` ID / `82.24` Blind OOD (`12/12` victories)**:

1. **Whole-Body &amp; 30-DoF 3D MuJoCo Robotics (`robotics`, 7 Arenas)**:
   - On 17-DoF 3D `Humanoid-v5` (`348-D` state), a `160,273`-parameter `[256, 256]` Behavioral-Cloned MLP drifts off its demonstration tube (`38.5` ID) and gets knocked flat (`17.3` OOD) when hit by a **25-Newton 3D torso shove**. By contrast, `3.2 KB` of code encoding Newton's 3rd Law (`servo + balance * (reaction - servo.sum())`) redistributes missing torso roll/pitch reaction across the weight-bearing hip and steps the swing foot toward lateral velocity `vy`, scoring **`99.9` ID / `79.8` OOD (`+62.5` win)**.
   - On 28-DoF `AdroitHandDoor-v2`, an `83,996`-parameter Neural Policy learns nominal trajectory timing (`79.3` ID) and stalls against `2.2×` stiffer OOD door hinges (`61.2`), whereas a closed-loop Moore contact state machine with integral force compensation reaches **`95.8` ID / `92.6` OOD (`+31.4` win)**.

2. **Zero-Gradient Real Visual Recognition (`vision`, 3 TorchVision Arenas)**:
   - Standard `3×3` BatchNorm ConvNets (`256K–422K` params) lack non-linear spatial despiking or explicit illumination-plane invariance: `4%` sensor impulse shot noise + illumination tint drops `ConvNet-4` on `CIFAR-10-C` to `37.8%` and `Fashion-MNIST` to `50.4%`.
   - `3×3` median despiking + border illumination-plane projection + ZCA/`pinverse` natural patch pyramids + Leave-One-Out Polynomial Kernel Ridge &amp; **Jiayi Weng's Class Co-Occurrence Second-Look Reranker** reach **`48.8%` (`+11.0%`)** on `CIFAR-10-C`, **`83.6%` (`+33.2%`)** on `Fashion-MNIST` OOD, and **`88.6% ID / 69.1% OOD` (`+31.4%`)** on real 659-character `Omniglot` 20-way 1-shot scripts.

3. **Algorithmic Discovery on Real Neural Networks (`discovery`, 2 Arenas)**:
   - On `train_real_mlp` — literally training a real **`76,330`-parameter ReLU MLP (`784 → 96 → 10`)** on real `Fashion-MNIST` mini-batches — `1.0–1.8 KB` of code combining **`Muon` 3-step Newton-Schulz matrix orthogonalization** (`X = 1.5X - 0.5 X Xᵀ X` on 2D weights `W1, W2`) with a **MAD/EMA batch spike gate** and `Lion sign()` bias updates achieves **`79.4% ID / 80.0% OOD`**, outperforming `AdamW` (`78.8% ID / 74.6% OOD`).
   - On `hex_vs_convnet`, `4.9 KB` of Kirchhoff two-distance potential + virtual-connection two-bridge defense + 2-ply Alpha-Beta defeats a real **`193,618`-parameter 4-layer Residual `HexConvNet`** (`100%` win rate against Policy+1-Ply Value Search).
