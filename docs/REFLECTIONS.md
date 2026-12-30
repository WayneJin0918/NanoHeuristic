# Empirical Reflections on Heuristic Learning: Real 20–30 DoF 3D ShadowHand Manipulation, Eigengrasp Primitives & Occam's Razor

> **Tribute & Acknowledgement:** Deeply inspired by **Jiayi Weng (`@trinkle23897`)**, [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ([`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)).

---

## 1. The 9-Task Real-3D + Classic Empirical Matrix (Strict `--id-only` → Blind OOD)

| Track | Task | `nano_baseline` (`13.1` SLOC) | `small_harness` (`40.4` SLOC) | `oracle_xhigh` (`108.3` SLOC) |
| :---: | :--- | :---: | :---: | :---: |
| `dex` | `adroit_door` (28-DoF 3D) | 10.3 / 11.0 / **28.6** `[8]` | 90.7 / 81.5 / **88.4** `[66]` | **95.8 / 92.6 / 95.2** `[116]` |
| `dex` | `adroit_hammer` (26-DoF 3D) | 4.3 / 5.3 / **23.9** `[9]` | 97.4 / 96.5 / **97.5** `[46]` | **97.3 / 97.0 / 97.7** `[113]` |
| `dex` | `adroit_relocate` (30-DoF 3D) | 15.7 / 16.7 / **33.0** `[8]` | **100 / 100 / 100.0** `[43]` | 100 / 96.7 / **98.5** `[88]` |
| `dex` | `adroit_pen` (24-DoF 3D) | 28.1 / 24.1 / **40.7** `[7]` | 83.1 / **63.3** / **77.6** `[19]` | **97.7** / 59.8 / **81.1** `[93]` |
| `dex` | `dactyl_block` (20-DoF + 92-Touch 3D) | 19.1 / 25.5 / **38.2** `[7]` | 75.0 / 67.9 / **76.8** `[27]` | **100 / 82.9 / 92.3** `[107]` |
| `classic` | `control_pendulum` | 1.3 / 1.0 / **20.9** `[13]` | 91.3 / 64.6 / **81.0** `[40]` | **93.9 / 85.1 / 91.2** `[100]` |
| `classic` | `vision_shapetex` | 56.9 / 28.5 / **52.8** `[14]` | 96.7 / 59.0 / **80.0** `[28]` | **98.6 / 77.7 / 89.5** `[118]` |
| `classic` | `game_hexgrid` | 0.0 / 0.0 / **20.0** `[18]` | 100 / 85.0 / **91.3** `[43]` | **100 / 95.0 / 97.8** `[120]` |
| `classic` | `plan_logistics` | 16.0 / 5.7 / **28.2** `[34]` | 77.1 / 56.0 / **72.2** `[52]` | **89.8 / 76.8 / 82.7** `[120]` |
| **Track** | **Real 3D ShadowHand (`dex`, 5)** | 15.49 / 16.54 / **32.86** | **89.24 / 81.86 / 88.07** | **98.16 / 85.79 / 92.96** |
| **Track** | **Classic Cross-Domain (`classic`, 4)** | 18.57 / 8.82 / **30.47** | 91.26 / 66.14 / **81.10** | **95.57 / 83.64 / 90.26** |
| **All 9** | **Overall Benchmark** | 16.86 / 13.11 / **31.80** | **90.14 / 74.87 / 84.97** | **97.01 / 84.83 / 91.76** |

---

## 2. Three Core Insights from Real 20–30 DoF 3D Dexterous Manipulation

1. **~100 Lines of Pure Code Solves 20–30 DoF 3D ShadowHand Manipulation (`98.16` ID / `85.79` Blind OOD / `92.96` NH)**:
   - Without a single neural weight, VR teleop trajectory, or gradient update, pure Python policies discover exact physical invariants: **Adroit arm equilibrium anchoring (`u_eq = 0.4 * q`)**, **3D rigid tool-head FK (`97.0` Blind OOD on `adroit_hammer`)**, **Riemannian $S^2$ geodesic log-map orientation control + stall-gated integral trim (`adroit_pen`)**, and a **4-pole cube-symmetric $\cos(4\theta)/\sin(4\theta)$ quadrature palm wave with live 92-channel tactile slip recovery (`82.9` Blind OOD on `dactyl_block`)** at **`0.03 ms/step` (>30,000 Hz CPU)**.
2. **Eigengrasp & Impedance Primitives Close `91.9%` of the Small-Model Gap on 3D Hands (`32.44 → 88.07 NH`)**:
   - Without biomechanical primitives, naive small-model templates + coordinate `AutoTuner` plateaued at `32.44 NH` on 3D ShadowHand (unable to guess 28D MuJoCo actuator center/range normalization or `0.4 * q` equilibrium).
   - Once we distilled verified **3D Eigengrasp & Impedance Primitives** (`adroit_act_norm`, `shadowhand_tendon_synergy`, `euler_rigid_offset`, `s2_geodesic_error`, `quat_z_tilt_error`, `dactyl_palm_gait_project`) into `nanoheuristic/primitives.py`, **40-SLOC `small_harness` policies + 1-round `AutoTuner` jumped +55.6 NH points (`32.44 → 88.07 NH` on `dex`, `54.03 → 84.97 NH` overall)!**
3. **Occam's Razor Strikes Twice in 3D Blind OOD (`adroit_relocate` & `adroit_pen`)**:
   - On `adroit_relocate`, the **43-SLOC `small_harness` policy achieved `100.0 / 100.0` (`100.0 NH`)**, beating the 88-SLOC Oracle (`96.69` OOD).
   - On `adroit_pen`, the **19-SLOC proportional $S^2$ `small_harness` policy achieved `63.34` Blind OOD**, outperforming the 93-SLOC stateful Oracle (`59.82` OOD) under heavier/slipperier pen dynamics—proving why `H-Eval` weights **Blind OOD (`45%`) + Parsimony (`10%`)** above ID (`35%`)!
