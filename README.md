<div align="center">

<h1>NanoHeuristic</h1>
<h3>Ultra-Minimalist Benchmark, Evaluation &amp; Optimization Harness for Heuristic Learning<br/><sub>5 Real-3D MuJoCo ShadowHand Benchmarks (20–30 DoF) + 4 Classic Cross-Domain Tasks · 13.1 Avg SLOC Starter Baseline · Zero Neural Nets · Zero Gradients</sub></h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/Inspired%20by-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/Upstream%20Inspiration-Trinkle23897%2Fbeating--neural--nets-202124?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="index.html"><img src="https://img.shields.io/badge/Blog%20%26%203D%20ShadowHand%20Lab-Live-1A73E8?style=flat-square" alt="Blog & 3D Lab" /></a>
  <a href="docs/REFLECTIONS.md"><img src="https://img.shields.io/badge/Oracle%20NH--Score-91.73%20(Dex%2092.83)-1F9D55?style=flat-square" alt="91.73 NH" /></a>
  <a href="nanoheuristic/solutions/baseline"><img src="https://img.shields.io/badge/Nano%20Baseline-7.8%20SLOC%20(Dex)%20%7C%2013.1%20Overall-C96442?style=flat-square" alt="13.1 Avg SLOC" /></a>
  <a href="README_ZH.md"><img src="https://img.shields.io/badge/文档-中文-1A73E8?style=flat-square" alt="中文文档" /></a>
</p>

<br />

<img src="assets/demos/shadowhand_5task_ood_hero.gif" alt="Real 3D MuJoCo ShadowHand & OpenAI Dactyl Pure-Code Rollouts (Blind OOD)" width="98%" />

<sub><i>Real 3D MuJoCo GPU-EGL rollouts (+ contact close-up PiP) under <b>Blind OOD physical domain shifts</b> — solved by ~100 lines of pure Python (zero neural networks, zero VR teleop demos, zero gradient descent): 28-DoF Door Unlatching (<code>95.2 NH</code>), 26-DoF Hammer Nail-Driving (<code>97.7 NH</code>), 30-DoF Sphere Relocation (<code>98.5 NH</code>), 24-DoF Pen Twirling (<code>80.5 NH</code>), and 20-DoF OpenAI Dactyl 92-Tactile Cube Rotation (<code>92.3 NH</code>).</i></sub>

</div>

<br />

## Credits &amp; Tribute to Jiayi Weng (`@trinkle23897`)

**NanoHeuristic** is directly inspired by and built in tribute to **Jiayi Weng ([`@trinkle23897`](https://github.com/Trinkle23897))** and his landmark research on **Heuristic Learning (HL)**:

- **Foundational Essay**: [**Beating Neural Nets with Code**](https://trinkle23897.github.io/beating-neural-nets/) *(Dec 24, 2026)* &amp; earlier *Learning Beyond Gradients (LBG)*
- **Open-Source Repository**: [**`Trinkle23897/beating-neural-nets`**](https://github.com/Trinkle23897/beating-neural-nets)

In *Beating Neural Nets with Code*, Jiayi Weng showed that pure agent-written code — with **zero neural networks, zero gradient descent, and zero runtime tokens** — reaches `66.0%` top-1 on ImageNet-1K (nearly +10 points ahead of AlexNet in `237` lines), `72.07%` / `79.66%` on CIFAR-100, `413,929` on *Montezuma's Revenge*, `7/11` wins vs. SAC/TQC on MuJoCo v5, and `75.0%` vs. Pachi 500 at 19×19 Go in `2,000` lines of C++.

**What NanoHeuristic Adds**:
1. **Real 20-to-30 DoF 3D MuJoCo Anthropomorphic Dexterous Hand Benchmarks (`--track dex`)**: Can pure code solve the exact `Adroit` &amp; `OpenAI Dactyl` ShadowHand benchmarks (`Door`, `Hammer`, `Relocate`, `Pen`, `92-Tactile Cube`) long regarded as requiring offline human VR demonstrations (`DAPG` / `D4RL`) or massive GPU RL? **Yes — our ID-only Pure-Code Oracle reaches `98.16` ID (`100%` success on all 5!) and `85.49` Blind OOD (`92.83` NH-Score) in `98.6` average SLOC at `0.03 ms/step` CPU!**
2. **Ultra-Minimalist `7.8`-SLOC (Dex) / `13.1`-SLOC (Overall) `nano_baseline`**: Deliberately concise ~8-line starter policies (`31.80` NH-Score) with massive headroom so anyone in the community can start climbing the leaderboard in 30 seconds.
3. **Principled 5-Pillar `H-Eval` (`Blind OOD 45% > ID 35%` + AST `IntegrityGuard` + Speed + Parsimony)** + **Built-in Dual-Camera 3D EGL Video Renderer (`nanoheuristic render`)**.

---

## 9-Task Leaderboard: Real 3D ShadowHand (`dex`) + Classic HL (`classic`)

All optimizers were **strictly locked to `--id-only`** — zero access to OOD seeds or OOD physical perturbations (`2.2×` stiffer door springs, `1.4×` heavier hammer + `1.8×` stiffer nail, slippery spheres/pens/cubes, wind gusts, broken color shortcuts, 2-ply Hex opponents, 18×18 tight-battery maps).

| Tier | Description | 3D Dex OOD | Classic OOD | **Overall ID** | **Blind OOD** | Avg SLOC | **Overall NH-Score** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nano_baseline`** | **Ultra-minimalist starter (`v20`)** | 16.54 | 8.82 | 16.86 | **13.11** | **13.1** *(Dex 7.8!)* | **31.80** |
| **`small_harness`** | **Small Scaffold + `AutoTuner` (`v21`)** | 15.59 | 66.14 | 49.16 | **38.05** | **32.9** | **54.03** |
| **`oracle_xhigh`** | **`Gemini Neon (XHigh)` ID-Only (`v22`)** | **85.49** | **83.64** | **97.01** | **84.67** | **105.7** | **91.73** |

### Per-Task Breakdown (`ID / Blind OOD / NH-Score [SLOC]`)

| Track | Task | 3D Embodiment / OOD Shift | `nano_baseline` *(Starter)* | `small_harness` *(0-GD)* | `oracle_xhigh` *(ID-Only)* |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **`dex`** | `adroit_door` | 28-DoF ShadowHand Door (2.2× stiff latch/hinge) | 10.3 / 11.0 / **28.6** `[8]` | 9.4 / 9.2 / **27.5** `[31]` | **95.8 / 92.6 / 95.2** `[116]` |
| **`dex`** | `adroit_hammer` | 26-DoF ShadowHand Hammer (1.4× mass, 1.8× nail) | 4.3 / 5.3 / **23.9** `[9]` | 4.3 / 5.3 / **23.9** `[29]` | **97.3 / 97.0 / 97.7** `[113]` |
| **`dex`** | `adroit_relocate` | 30-DoF ShadowHand Ball (1.4× mass, 0.7× friction) | 15.7 / 16.7 / **33.0** `[8]` | 29.6 / 24.7 / **41.5** `[28]` | **100 / 96.7 / 98.5** `[88]` |
| **`dex`** | `adroit_pen` | 24-DoF ShadowHand Pen Twirl (heavier slippery pen) | 28.1 / 24.1 / **40.7** `[7]` | 15.1 / 14.4 / **31.7** `[20]` | **97.7 / 58.3 / 80.5** `[69]` |
| **`dex`** | `dactyl_block` | 20-DoF OpenAI Dactyl + 92 Tactile Cube RotateZ | 19.1 / 25.5 / **38.2** `[7]` | 19.1 / 24.3 / **37.6** `[25]` | **100 / 82.9 / 92.3** `[107]` |
| **`classic`** | `control_pendulum` | Underactuated Swing-Up (+25% mass, wind, 2× noise) | 1.3 / 1.0 / **20.9** `[13]` | 91.3 / 64.6 / **81.0** `[40]` | **93.9 / 85.1 / 91.2** `[100]` |
| **`classic`** | `vision_shapetex` | Zero-NN 24×24 Vision (broken color shortcuts) | 56.9 / 28.5 / **52.8** `[14]` | 96.7 / 59.0 / **79.7** `[28]` | **98.6 / 77.7 / 89.5** `[118]` |
| **`classic`** | `game_hexgrid` | 7×7 Hex Adversarial Search (2-ply opp, rand open) | 0.0 / 0.0 / **20.0** `[18]` | 100 / 85.0 / **91.2** `[43]` | **100 / 95.0 / 97.8** `[120]` |
| **`classic`** | `plan_logistics` | Fog-of-War Routing (18×18 denser tight-battery) | 16.0 / 5.7 / **28.2** `[34]` | 77.1 / 56.0 / **72.2** `[52]` | **89.8 / 76.8 / 83.0** `[120]` |

---

## Quick Start: Benchmark &amp; Render 3D ShadowHand Rollouts in 30s

```bash
git clone https://github.com/WayneJin0918/NanoHeuristic.git
cd NanoHeuristic
pip install -e ".[dev]"

# 1. Run the 9-task Nano Baseline (~15s total on CPU, including all 5 3D MuJoCo ShadowHand tasks!)
nanoheuristic suite --dir nanoheuristic/solutions/baseline --tier nano_baseline --track all
nanoheuristic suite --dir nanoheuristic/solutions/oracle --tier oracle_xhigh --track dex

# 2. Render a dual-camera (Main + Contact PiP) 3D MuJoCo side-by-side MP4 comparing your policy vs Baseline!
MUJOCO_GL=egl nanoheuristic render --task adroit_hammer \
  --compare nanoheuristic/solutions/baseline/adroit_hammer.py \
  --solution nanoheuristic/solutions/oracle/adroit_hammer.py \
  --ood --out assets/demos/my_hammer_compare.mp4
```

---

## Citation

Please cite **Jiayi Weng's foundational Heuristic Learning work** first and foremost alongside NanoHeuristic:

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
