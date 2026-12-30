<div align="center">

<h1>NanoHeuristic</h1>
<h3>Ultra-Minimalist Benchmark, Evaluation &amp; Optimization Harness for Heuristic Learning<br/><sub>5 Real-3D MuJoCo ShadowHand Benchmarks (20–30 DoF) + 4 Classic Cross-Domain Tasks · 13.1 Avg SLOC Starter Baseline · Zero Neural Nets · Zero Gradients</sub></h3>

<p>
  <a href="https://trinkle23897.github.io/beating-neural-nets/"><img src="https://img.shields.io/badge/Inspired%20by-Jiayi%20Weng%20(%40trinkle23897)-0F766E?style=flat-square" alt="Inspired by Jiayi Weng" /></a>
  <a href="https://github.com/Trinkle23897/beating-neural-nets"><img src="https://img.shields.io/badge/Upstream%20Inspiration-Trinkle23897%2Fbeating--neural--nets-202124?style=flat-square&logo=github" alt="Beating Neural Nets Repo" /></a>
  <a href="index.html"><img src="https://img.shields.io/badge/Blog%20%26%203D%20ShadowHand%20Lab-Live-1A73E8?style=flat-square" alt="Blog & 3D Lab" /></a>
  <a href="docs/REFLECTIONS.md"><img src="https://img.shields.io/badge/Oracle%20NH--Score-91.76%20(Dex%2092.96)-1F9D55?style=flat-square" alt="91.76 NH" /></a>
  <a href="nanoheuristic/primitives.py"><img src="https://img.shields.io/badge/Small%2BHarness-84.97%20NH%20(Dex%2088.07%20in%2040%20SLOC)-7C3AED?style=flat-square" alt="84.97 Small Harness" /></a>
  <a href="nanoheuristic/solutions/baseline"><img src="https://img.shields.io/badge/Nano%20Baseline-7.8%20SLOC%20(Dex)%20%7C%2013.1%20Overall-C96442?style=flat-square" alt="13.1 Avg SLOC" /></a>
  <a href="README_ZH.md"><img src="https://img.shields.io/badge/文档-中文-1A73E8?style=flat-square" alt="中文文档" /></a>
</p>

<br />

<img src="assets/demos/shadowhand_5task_ood_hero.gif" alt="Real 3D MuJoCo ShadowHand & OpenAI Dactyl Pure-Code Rollouts (Blind OOD)" width="98%" />

<sub><i>Studio-lit Real 3D MuJoCo GPU-EGL rollouts (+ dynamic object-tracking <code>CONTACT CAM</code> PiP &amp; live completion gauge) under <b>Blind OOD physical domain shifts</b> — solved by ~100 lines of pure Python (zero neural networks, zero VR teleop demos, zero gradient descent): 28-DoF Door Unlatching (<code>95.2 NH</code>), 26-DoF Hammer Nail-Driving (<code>97.7 NH</code>), 30-DoF Sphere Relocation (<code>98.5 NH</code> Oracle / <code>100.0 NH</code> 43-SLOC Small+Harness!), 24-DoF Pen Twirling (<code>81.1 NH</code>), and 20-DoF OpenAI Dactyl 92-Tactile Cube Rotation (<code>92.3 NH</code>).</i></sub>

</div>

<br />

## Credits &amp; Tribute to Jiayi Weng (`@trinkle23897`)

**NanoHeuristic** is directly inspired by and built in tribute to **Jiayi Weng ([`@trinkle23897`](https://github.com/Trinkle23897))** and his landmark research on **Heuristic Learning (HL)**:

- **Foundational Essay**: [**Beating Neural Nets with Code**](https://trinkle23897.github.io/beating-neural-nets/) *(Dec 24, 2026)* &amp; earlier *Learning Beyond Gradients (LBG)*
- **Open-Source Repository**: [**`Trinkle23897/beating-neural-nets`**](https://github.com/Trinkle23897/beating-neural-nets)

In *Beating Neural Nets with Code*, Jiayi Weng showed that pure agent-written code — with **zero neural networks, zero gradient descent, and zero runtime tokens** — reaches `66.0%` top-1 on ImageNet-1K (nearly +10 points ahead of AlexNet in `237` lines), `72.07%` / `79.66%` on CIFAR-100, `413,929` on *Montezuma's Revenge*, `7/11` wins vs. SAC/TQC on MuJoCo v5, and `75.0%` vs. Pachi 500 at 19×19 Go in `2,000` lines of C++.

**What NanoHeuristic Adds**:
1. **Real 20-to-30 DoF 3D MuJoCo Anthropomorphic Dexterous Hand Benchmarks (`--track dex`)**: Pure Python policies (`0.03 ms/step` CPU) reach **`98.16` ID (`100%` success on all 5!) and `85.79` Blind OOD (`92.96` NH-Score)** on the exact `Adroit` &amp; `OpenAI Dactyl` 3D ShadowHand benchmarks (`Door`, `Hammer`, `Relocate`, `Pen`, `92-Tactile Cube`).
2. **3D Eigengrasp &amp; Impedance Primitives Empower Small Models (`32.44 → 88.07 NH` on 3D Dex!)**: Distilling verified biomechanical hand synergies, `0.4 * q` arm equilibrium scaling, 3D tool-head FK, and $S^2$/$SO(3)$ orientation errors into [`nanoheuristic/primitives.py`](nanoheuristic/primitives.py) + 0-GD [`AutoTuner`](nanoheuristic/opt.py) lets **40-SLOC `small_harness` policies close `91.9%` of the gap to Frontier Oracle on 3D ShadowHand (`88.07` vs `92.96` NH)** — and even **beat** the 88–93 SLOC Oracle on Blind OOD in `adroit_relocate` (`100.0` vs `96.7`) and `adroit_pen` (`63.3` vs `59.8`) via Occam's Razor!
3. **Ultra-Minimalist `7.8`-SLOC (Dex) / `13.1`-SLOC (Overall) `nano_baseline` + Studio Dual-Camera 3D EGL Renderer (`nanoheuristic render`)**.

---

## 9-Task Leaderboard: Real 3D ShadowHand (`dex`) + Classic HL (`classic`)

All optimizers were **strictly locked to `--id-only`** — zero access to OOD seeds or OOD physical perturbations (`2.2×` stiffer door springs, `1.4×` heavier hammer + `1.8×` stiffer nail, slippery spheres/pens/cubes, wind gusts, broken color shortcuts, 2-ply Hex opponents, 18×18 tight-battery maps).

| Tier | Description | 3D Dex NH *(OOD)* | Classic NH *(OOD)* | **Overall ID** | **Blind OOD** | Avg SLOC | **Overall NH-Score** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nano_baseline`** | **Ultra-minimalist starter (`v20`)** | 32.86 *(16.54)* | 30.47 *(8.82)* | 16.86 | **13.11** | **13.1** *(Dex 7.8!)* | **31.80** |
| **`small_harness`** | **Eigengrasp Primitives + `AutoTuner` (`v21`)** | **88.07** *(81.86)* | **81.10** *(66.14)* | **90.14** | **74.87** | **40.4** | **84.97** |
| **`oracle_xhigh`** | **`Gemini Neon (XHigh)` ID-Only (`v22`)** | **92.96** *(85.79)* | **90.26** *(83.64)* | **97.01** | **84.83** | **108.3** | **91.76** |

### Per-Task Breakdown (`ID / Blind OOD / NH-Score [SLOC]`)

| Track | Task | 3D Embodiment / OOD Shift | `nano_baseline` *(Starter)* | `small_harness` *(Primitives+0-GD)* | `oracle_xhigh` *(ID-Only)* |
| :---: | :--- | :--- | :---: | :---: | :---: |
| **`dex`** | `adroit_door` | 28-DoF ShadowHand Door (2.2× stiff latch/hinge) | 10.3 / 11.0 / **28.6** `[8]` | 90.7 / 81.5 / **88.4** `[66]` | **95.8 / 92.6 / 95.2** `[116]` |
| **`dex`** | `adroit_hammer` | 26-DoF ShadowHand Hammer (1.4× mass, 1.8× nail) | 4.3 / 5.3 / **23.9** `[9]` | 97.4 / 96.5 / **97.5** `[46]` | **97.3 / 97.0 / 97.7** `[113]` |
| **`dex`** | `adroit_relocate` | 30-DoF ShadowHand Ball (1.4× mass, 0.7× friction) | 15.7 / 16.7 / **33.0** `[8]` | **100 / 100 / 100.0** `[43]` | 100 / 96.7 / **98.5** `[88]` |
| **`dex`** | `adroit_pen` | 24-DoF ShadowHand Pen Twirl (heavier slippery pen) | 28.1 / 24.1 / **40.7** `[7]` | 83.1 / **63.3** / **77.6** `[19]` | **97.7** / 59.8 / **81.1** `[93]` |
| **`dex`** | `dactyl_block` | 20-DoF OpenAI Dactyl + 92 Tactile Cube RotateZ | 19.1 / 25.5 / **38.2** `[7]` | 75.0 / 67.9 / **76.8** `[27]` | **100 / 82.9 / 92.3** `[107]` |
| **`classic`** | `control_pendulum` | Underactuated Swing-Up (+25% mass, wind, 2× noise) | 1.3 / 1.0 / **20.9** `[13]` | 91.3 / 64.6 / **81.0** `[40]` | **93.9 / 85.1 / 91.2** `[100]` |
| **`classic`** | `vision_shapetex` | Zero-NN 24×24 Vision (broken color shortcuts) | 56.9 / 28.5 / **52.8** `[14]` | 96.7 / 59.0 / **80.0** `[28]` | **98.6 / 77.7 / 89.5** `[118]` |
| **`classic`** | `game_hexgrid` | 7×7 Hex Adversarial Search (2-ply opp, rand open) | 0.0 / 0.0 / **20.0** `[18]` | 100 / 85.0 / **91.3** `[43]` | **100 / 95.0 / 97.8** `[120]` |
| **`classic`** | `plan_logistics` | Fog-of-War Routing (18×18 denser tight-battery) | 16.0 / 5.7 / **28.2** `[34]` | 77.1 / 56.0 / **72.2** `[52]` | **89.8 / 76.8 / 82.7** `[120]` |

---

## Quick Start: Benchmark &amp; Render Studio 3D ShadowHand Rollouts in 30s

```bash
git clone https://github.com/WayneJin0918/NanoHeuristic.git
cd NanoHeuristic
pip install -e ".[dev]"

# 1. Run the 9-task Nano Baseline, Small+Harness, or Pure-Code Oracle (~15s on CPU!)
nanoheuristic suite --dir nanoheuristic/solutions/baseline --tier nano_baseline --track all
nanoheuristic suite --dir nanoheuristic/solutions/small_harness --tier small_harness --track dex
nanoheuristic suite --dir nanoheuristic/solutions/oracle --tier oracle_xhigh --track dex

# 2. Render a Studio-Lit Dual-Camera (Main + Tracking Contact PiP) 3D MuJoCo side-by-side MP4!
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
