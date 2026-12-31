# NanoHeuristic Charter & Heuristic Learning Index (HLI) Specification

*Tribute to **Jiayi Weng ([`@trinkle23897`](https://github.com/Trinkle23897))**, [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ([`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)).*

---

## 1. Our North-Star Goal (我们的核心目标)

> **Build a simple, practical, and cheat-proof Heuristic Learning benchmark ecosystem across diverse real-world tasks — evaluating every method holistically by (1) Total Learning Process Consumption, (2) Program Size & Code Complexity, and (3) Final ID + Blind-OOD Effectiveness against real trained Neural Networks.**
>
> **在更多真实下游任务上，构建更加「简单、实效、合规」的 Heuristic Learning（启发式代码学习）标准评估体系，从「Learning 过程总消耗 × 程序大小代码量 × 最终泛化效果」三个正交维度对启发式学习智能体进行综合度量。**

### Three Design Pillars (`简单 · 实效 · 合规`)

1. **简单 (Simple & Plug-and-Play)**:
   - **10-Line Task Onboarding (`register_simple_task`)**: Any real downstream problem (embodied control, visual recognition, sequence prediction, PDE physics, systems scheduling, tabular/time-series decision-making) onboards via a single pure-Python `eval_fn(module, split)` and automatically inherits AST + Entropy Compliance, `LearningLedger` auditing, `FailureSlicer` diagnostics, derivative-free `AutoTuner`, and `HLI` scoring.
   - **1-Class Solution Contract**: Every solution is a single dependency-light Python file (`Policy`, `Classifier`, `SequencePredictor`, `PdeSolver`, `Optimizer`, `HexAgent`) readable by humans in 60 seconds.
2. **实效 (Practical & Grounded Against Real Neural Networks)**:
   - **Zero Toy Puzzles**: Every arena uses real 3D physics (`MuJoCo`), real datasets (`CIFAR-10`, `Fashion-MNIST`, `Omniglot`), real Python source code, real nonlinear PDEs, or real neural network training (`76,330`-param MLP).
   - **Head-to-Head vs. H200-Trained PyTorch Neural Nets**: Every pure-code solution duels against a real trained PyTorch baseline (`MLPs`, `Goal-RL`, `ConvNets`, `ProtoNets`, `Residual ConvNets`, `AdamW`, `356K Causal GPT`, `279K Fourier FNO-1D`) on both **Clean (`ID`)** and **Distribution-Shifted (`Blind OOD`)** splits under real-time latency targets.
3. **合规 (Compliant, Cheat-Proof & Cryptographically Auditable)**:
   - **Layer 1 — Zero-NN / Zero-Autograd / Zero-I/O Sandbox**: Static AST verification banning deep learning / GBDT libraries (`torch`, `jax`, `tensorflow`, `xgboost`, `lightgbm`), autograd calls (`.backward()`, `.grad`), dynamic code execution (`eval`, `exec`), and network/filesystem I/O.
   - **Layer 2 — Anti-Weight-Smuggling & Lookup-Table MDL Guard**: Rejects oversized literal containers (`> 2,000` elements) AND scans every string/bytes literal via **Shannon Byte Entropy** ($H > 5.35\text{ bits/byte}$ for $\ge 256\text{ B}$ blobs) so pre-trained neural weights cannot be smuggled inside base64 or binary strings.
   - **Layer 3 — Zero-OOD-Leakage `LearningLedger`**: All diagnostic slicing (`FailureSlicer`), LLM code mutations, and `AutoTuner` trials are strictly restricted to the `ID` split (`ood_eval_trials == 0`), bound via SHA-256 to the frozen submitted `.py` file before one-shot `Blind OOD` evaluation.

---

## 2. The Heuristic Learning Index (`HLI`) Mathematical Specification

Accuracy alone encourages **50 KB spaghetti code** and **$500 brute-force evolutionary token burn**; code-golf alone rewards **broken 40-byte stubs**. **`HLI` ($\in [0, 100]$)** unifies all three dimensions with a capability gate:

$$\text{HLI}(p, \mathcal{L}) = G_{\text{comp}}(p, \mathcal{L}) \times \left[ 0.55\,\mathcal{Q}(p) + \min\!\left(1, \frac{\mathcal{Q}(p)}{45}\right) \cdot \Big( 0.25\,\mathcal{P}(p) + 0.20\,\mathcal{E}(\mathcal{L}) \Big) \right]$$

| Component | Weight | Measured Quantities | Exact Formula | Anti-Gaming Role |
| :--- | :---: | :--- | :--- | :--- |
| **`G_comp` (合规门控)** | Binary $\{0, 1\}$ | AST imports/calls, literal Shannon entropy, `ood_eval_trials == 0`, SHA-256 | $1$ iff all 3 compliance layers pass, else $0$ | Eliminates neural imports, smuggled base64 weights, lookup tables & OOD test leakage |
| **`HLI-Q` ($\mathcal{Q}$, 最终效果)** | **55%** | `ID` score, `Blind OOD` score, PyTorch NN scores, latency `ms` | $\text{clip}\big(0.75 Q_{\text{task}} + 18 \min(\frac{\rho_{\text{NN}}}{1.25}, 1.11) + 0.05 S_{\text{spd}}, 0, 100\big)$, where $Q_{\text{task}} = 0.35 S_{\text{ID}} + 0.65 S_{\text{OOD}}$ and $\rho_{\text{NN}} = Q_{\text{task}} / Q_{\text{NN}}$ | Prioritizes Blind-OOD generalization (65%), rewards beating trained Neural Nets ($\rho_{\text{NN}} \ge 1$), enforces real-time speed |
| **`HLI-P` ($\mathcal{P}$, 程序大小代码量)** | **25%** | `code_bytes` ($B$), `zlib_bytes` ($Z$, MDL proxy), `ast_nodes` ($A$), `SLOC` | $100 \exp\!\big(-0.14\ln_+\frac{B}{1500} - 0.12\ln_+\frac{Z}{750} - 0.10\ln_+\frac{A}{380}\big)$ | Joint Byte + Zlib-MDL + AST penalty prevents both bloated 50KB scripts and 1-line semicolon code-golf |
| **`HLI-E` ($\mathcal{E}$, 学习过程总消耗)** | **20%** | Synthesis tokens ($T_{\text{tok}}$), ID eval trials ($N_{\text{id}}$), wall time ($T_{\text{sec}}$) | $\text{LCU} = \frac{T_{\text{tok}}}{4000} + \frac{N_{\text{id}}}{8} + \frac{T_{\text{sec}}}{15}$, $\;\mathcal{E} = \frac{100}{1 + (\text{LCU}/25)^{0.75}}$ | Penalizes million-token brute-force evolutionary search; unverified ledgers default to conservative $\text{LCU}=25$ ($\mathcal{E}=50$) |
| **Capability Gate $\gamma(\mathcal{Q})$** | Multiplier | $\min(1, \mathcal{Q} / 45)$ | Scales $0.25\mathcal{P} + 0.20\mathcal{E}$ | Prevents trivial `return 0` stubs (`40 B`, `0 LCU`, $\mathcal{Q} \approx 5$) from harvesting free parsimony & economy points |

---

## 3. Empirical Findings Across 16 Real Arenas (`v60 → v61 → v62`)

| Tier / Paradigm | Mean Size (`Zlib MDL`) | Learning Budget (`LCU` / Arena) | Effectiveness `ID / OOD` | `HLI-Q` (55%) | `HLI-P` (25%) | `HLI-E` (20%) | **Composite `HLI`** | Wins vs PyTorch NNs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0_seed`** (0-Shot Starter) | `262 B` (`180 B`) | `0.21 LCU` (`~280` tok, `1` trial) | `25.5 / 16.6` | `25.1` | `100.0` | `97.3` | **`36.53` [D]** | `1 / 16` |
| **`v1_evolved`** (Small-Model Harness) | `1.2 KB` (`538 B`) | `2.76 LCU` (`~6.2K` tok, `8` trials) | `62.6 / 52.7` | `61.1` | `95.7` | `84.1` | **`69.57` [A]** | `11 / 16` (`511×` smaller) |
| **`v2_oracle`** (Grand-Slam Pure Code) | `3.7 KB` (`1.3 KB`) | `12.64 LCU` (`~36K` tok, `19` trials) | **`86.3 / 80.7`** | **`85.4`** | `73.7` | `62.8` | **`77.95` [S]** | **`16 / 16` (`167×` smaller)** |
| *PyTorch Neural Nets (H200 Ref)* | *`622 KB` float32* | *`~140 LCU` eq. (H200 GPU)* | *`70.8 / 44.6`* | *`56.2`* | *`9.2`* | *`23.5`* | *`0.0` (`42.5` unconst.)* | *Baseline* |
| **North-Star Target (`Tier SS`)** | **`<= 1.8 KB`** | **`<= 3.0 LCU`** (`<8K` tok) | **`>= 85 / 80`** | **`>= 86`** | **`>= 92`** | **`>= 83`** | **`>= 88.0` [SS]** | **`16 / 16+` Across 50+ Arenas** |

---

## 4. Roadmap: Scaling Simple, Practical & Compliant HLI Across More Tasks

Because `register_simple_task` reduces new arena onboarding to **10–15 lines of Python**, NanoHeuristic scales cleanly along 3 phases:
- **Phase I (Completed — 16 Flagship Arenas across 8 Neural Architecture Families)**: 9 Real-3D MuJoCo Embodied Robots/Hands (`FrankaKitchen`, `AntMaze`, `Humanoid`, `HalfCheetah`, `Walker2d`, `ShadowHand`, `Dactyl`), 3 Real TorchVision Datasets (`CIFAR-10`, `Fashion-MNIST`, `Omniglot`), and 4 Discovery Solvers (`Code vs Causal GPT`, `Shockwave PDE vs FNO-1D`, `76K-MLP Optimizer vs AdamW`, `Hex vs 194K Residual ConvNet`).
- **Phase II (Systems, Time-Series & Tabular Shift Expansion — 16 → 40 Arenas)**: Real LLM Systems Heuristics (`KV-Cache Eviction`, `Speculative Decoding Draft Acceptance`, `GPU Batch Scheduling`), Industrial/Biomedical Multi-Sensor Drift & Anomaly Detection, and Distribution-Shifted Tabular Risk Scoring vs. GBDTs/TabTransformers.
- **Phase III (Open Community Leaderboard & Distilled Small-Model Agents — 40 → 100+ Arenas)**: Standardized PR submission via `nanoheuristic learn` + `nanoheuristic verify-submission`, tracking which open-weight small models (`3B–8B`) can achieve **`Tier SS` (`HLI >= 88.0`)** under strict `< 3.0 LCU` learning budgets.
