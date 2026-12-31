<div align="center">

<img src="assets/readme/banner.png" alt="NanoHeuristic" width="100%" />

<h3>Tiny, readable programs vs. trained neural networks.</h3>

<p>
  <a href="https://waynejin0918.github.io/NanoHeuristic/"><b>Project Page</b></a>
  &nbsp;·&nbsp;
  <a href="https://waynejin0918.github.io/NanoHeuristic/demo.html"><b>Interactive Lab</b></a>
  &nbsp;·&nbsp;
  <a href="docs/HLI_CHARTER.md"><b>HLI Charter</b></a>
  &nbsp;·&nbsp;
  <a href="README_ZH.md"><b>中文</b></a>
</p>

<p>
  <img src="https://img.shields.io/badge/arenas-16-225D8E?style=flat-square" alt="16 arenas" />
  <img src="https://img.shields.io/badge/domains-6-225D8E?style=flat-square" alt="6 domains" />
  <img src="https://img.shields.io/badge/neural_baselines-8_families-D95E34?style=flat-square" alt="8 neural families" />
  <img src="https://img.shields.io/badge/blind--OOD_wins-16%2F16-225D8E?style=flat-square" alt="16/16" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-64748B?style=flat-square" alt="Apache-2.0" />
</p>

</div>

<br />

<p align="center">
  <img src="assets/nanoheuristic_10s_hero.gif" alt="NanoHeuristic film" width="100%" />
</p>

NanoHeuristic is a small benchmark for one question: **how far can plain, human-readable Python go against trained neural networks once the data shifts?** No weights, no backprop — each solution is a single file you can read in a minute, evaluated head-to-head against a real PyTorch model on held-out, distribution-shifted test sets.

Huge credit to **Jiayi Weng** ([@trinkle23897](https://github.com/Trinkle23897)), whose [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) sparked this project and already showed pure code beating neural nets across both control and non-control tasks. **NanoHeuristic** turns that idea into an open, cheat-proof playground — inviting everyone to explore how far heuristic learning can go across more domains, optimize existing cases, or contribute new ones.

## Six domains, one benchmark

<p align="center">
  <img src="assets/readme/domains.png" alt="Six domains" width="100%" />
</p>

| | Domain | Arenas | Neural baseline |
| :-- | :-- | :-- | :-- |
| 01 | **Vision** | CIFAR-10 · Fashion-MNIST · Omniglot 1-shot | ConvNet · LeNet-BN · ProtoNet |
| 02 | **Code** | Python next-byte prediction | 2-layer causal GPT |
| 03 | **Physics** | High-Reynolds Burgers shockwaves | FNO-1D |
| 04 | **Optimizers** | Training a 76K-param MLP | AdamW |
| 05 | **Strategy** | 7×7 Hex | Residual policy-value ConvNet |
| 06 | **Robotics** | Humanoid · Walker · Cheetah · AntMaze · Franka Kitchen · Adroit Door / Hammer / Relocate · Dactyl | DAgger / BC MLP policies |

Every arena has an in-distribution split and a **blind OOD split** (lighting and sensor noise, unseen writers, 10× lower viscosity, unseen code modules, gradient spikes, external pushes, stiffer latches, heavier payloads…). Code never sees the OOD split while it is being written or tuned.

## Results at a glance

| | Mean program size | ID / OOD score | Wins vs. NN (OOD) | HLI |
| :-- | :--: | :--: | :--: | :--: |
| `v0_seed` | 262 B | 25.5 / 16.6 | 1 / 16 | 36.5 · D |
| `v1_evolved` | 1.2 KB | 62.6 / 52.7 | 11 / 16 | 69.6 · A |
| **`v2_oracle`** | **3.7 KB** | **86.3 / 80.7** | **16 / 16** | **78.0 · S** |
| *PyTorch NNs* | *622 KB of weights* | *70.8 / 44.6* | — | *42.5 ref.* |

The largest gaps show up under shift: a 28-line spectral solver tracks shock fronts where FNO-1D rings, a copy-pointer reuses unseen identifiers a small GPT has never seen, and closed-loop controllers keep walking after a lateral push. Where the networks still win (e.g. clean CIFAR-10), the table says so.

<details>
<summary><b>Full 16-arena leaderboard</b></summary>
<br />

| Domain | Arena | NN weights | Code | ID / OOD (code) | ID / OOD (NN) | HLI |
| :-- | :-- | --: | --: | :--: | :--: | :--: |
| Robotics | `franka_kitchen` | 329 KB | 4.9 KB | 87.5 / 66.1 | 41.2 / 9.7 | 72.9 A |
| Robotics | `ant_maze_nav` | 378 KB | 3.5 KB | 95.6 / 92.8 | 73.8 / 25.7 | 83.1 S |
| Robotics | `humanoid_run` | 626 KB | 3.2 KB | 99.9 / 79.8 | 38.5 / 17.3 | 80.9 S |
| Robotics | `cheetah_sprint` | 284 KB | 4.4 KB | 86.1 / 76.9 | 68.8 / 36.2 | 75.7 A |
| Robotics | `walker_biped` | 284 KB | 2.6 KB | 99.6 / 86.3 | 88.9 / 72.4 | 82.7 S |
| Robotics | `adroit_door` | 328 KB | 5.1 KB | 95.8 / 92.6 | 79.3 / 61.2 | 80.5 S |
| Robotics | `adroit_hammer` | 333 KB | 4.9 KB | 97.9 / 97.8 | 95.5 / 87.3 | 80.1 S |
| Robotics | `adroit_relocate` | 330 KB | 3.5 KB | 97.1 / 94.4 | 74.3 / 57.3 | 83.9 S |
| Robotics | `dactyl_tactile` | 448 KB | 4.7 KB | 89.8 / 77.5 | 64.1 / 34.2 | 75.5 A |
| Vision | `cifar10_real` | 1.00 MB | 4.9 KB | 61.0 / 48.8 | 73.5 / 37.8 | 61.2 B |
| Vision | `fmnist_real` | 1.65 MB | 4.4 KB | 85.5 / 83.6 | 85.9 / 50.4 | 77.1 A |
| Vision | `omniglot_real` | 437 KB | 2.9 KB | 88.6 / 69.1 | 80.8 / 37.8 | 77.5 A |
| Scripts | `code_vs_gpt` | 1.39 MB | 2.6 KB | 55.1 / 46.4 | 42.1 / 27.9 | 67.6 B |
| Physics | `pde_vs_fno` | 1.09 MB | 1.3 KB | 100.0 / 99.5 | 97.2 / 34.5 | 93.3 SS |
| Optimizers | `train_real_mlp` | 298 KB | 1.8 KB | 79.4 / 80.0 | 78.8 / 74.6 | 78.7 S |
| Strategy | `hex_vs_convnet` | 756 KB | 4.9 KB | 62.5 / 100.0 | 50.0 / 50.0 | 76.6 A |

Source: [`benchmarks/v62_oracle_hli.json`](benchmarks/v62_oracle_hli.json)
</details>

## How it is scored

Accuracy alone rewards 50 KB of special cases and unlimited search. NanoHeuristic scores each submission with the **Heuristic Learning Index (HLI, 0–100)**:

- **Quality (55%)** — ID and blind-OOD score, weighted toward OOD, plus the margin over the neural baseline.
- **Parsimony (25%)** — bytes, zlib size and AST size of the program.
- **Learning cost (20%)** — tokens, ID evaluations and wall-clock spent writing it.

A submission scores zero unless it passes three checks: no neural / autograd / I/O imports, no smuggled weights (literal-size and byte-entropy guards), and a SHA-256 ledger proving the OOD split was never touched.

<details>
<summary><b>Formula</b></summary>
<br />

$$\text{HLI} = G_{\text{comp}} \times \left[ 0.55\,\mathcal{Q} + \min\!\left(1, \tfrac{\mathcal{Q}}{45}\right)\left(0.25\,\mathcal{P} + 0.20\,\mathcal{E}\right) \right]$$

See [`docs/HLI_CHARTER.md`](docs/HLI_CHARTER.md) for every term.
</details>

## Quickstart

```bash
pip install -e ".[dev]"

# Score all 16 arenas
OMP_NUM_THREADS=8 nanoheuristic suite --dir nanoheuristic/solutions/oracle --tier v2_oracle

# Duel one program against its neural baseline
nanoheuristic eval --task pde_vs_fno --solution nanoheuristic/solutions/oracle/pde_vs_fno.py

# Audited, ID-only learning loop, then verify a submission
nanoheuristic learn --task pde_vs_fno --solution nanoheuristic/solutions/small_harness/pde_vs_fno.py --rounds 2
nanoheuristic verify-submission benchmarks/v62_oracle_hli.json
```

Adding a task takes about ten lines with `register_simple_task` — see the [charter](docs/HLI_CHARTER.md).

## Contributing

New arenas are the most useful contribution: systems heuristics (KV-cache eviction, scheduling), time series, tabular shift. Issue templates for [proposing a task](.github/ISSUE_TEMPLATE/propose_task.md) and [submitting a heuristic](.github/ISSUE_TEMPLATE/submit_heuristic.md) are included.

## Acknowledgements

Inspired by Jiayi Weng's [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ([repo](https://github.com/Trinkle23897/beating-neural-nets)).
