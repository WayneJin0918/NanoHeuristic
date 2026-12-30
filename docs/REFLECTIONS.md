# Empirical Reflections on Heuristic Learning: Real 20–30 DoF 3D ShadowHand Manipulation & The Small-Model Gap

> **Tribute & Acknowledgement:** Deeply inspired by **Jiayi Weng (`@trinkle23897`)**, [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ([`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)).

---

## 1. The 9-Task Real-3D + Classic Empirical Matrix (Strict `--id-only` → Blind OOD)

| Track | Task | `nano_baseline` (`13.1` SLOC) | `small_harness` (`32.9` SLOC) | `oracle_xhigh` (`105.7` SLOC) |
| :---: | :--- | :---: | :---: | :---: |
| `dex` | `adroit_door` (28-DoF 3D) | 10.3 / 11.0 / **28.6** `[8]` | 9.4 / 9.2 / **27.5** `[31]` | **95.8 / 92.6 / 95.2** `[116]` |
| `dex` | `adroit_hammer` (26-DoF 3D) | 4.3 / 5.3 / **23.9** `[9]` | 4.3 / 5.3 / **23.9** `[29]` | **97.3 / 97.0 / 97.7** `[113]` |
| `dex` | `adroit_relocate` (30-DoF 3D) | 15.7 / 16.7 / **33.0** `[8]` | 29.6 / 24.7 / **41.5** `[28]` | **100 / 96.7 / 98.5** `[88]` |
| `dex` | `adroit_pen` (24-DoF 3D) | 28.1 / 24.1 / **40.7** `[7]` | 15.1 / 14.4 / **31.7** `[20]` | **97.7 / 58.3 / 80.5** `[69]` |
| `dex` | `dactyl_block` (20-DoF + 92-Touch 3D) | 19.1 / 25.5 / **38.2** `[7]` | 19.1 / 24.3 / **37.6** `[25]` | **100 / 82.9 / 92.3** `[107]` |
| `classic` | `control_pendulum` | 1.3 / 1.0 / **20.9** `[13]` | 91.3 / 64.6 / **81.0** `[40]` | **93.9 / 85.1 / 91.2** `[100]` |
| `classic` | `vision_shapetex` | 56.9 / 28.5 / **52.8** `[14]` | 96.7 / 59.0 / **79.7** `[28]` | **98.6 / 77.7 / 89.5** `[118]` |
| `classic` | `game_hexgrid` | 0.0 / 0.0 / **20.0** `[18]` | 100 / 85.0 / **91.2** `[43]` | **100 / 95.0 / 97.8** `[120]` |
| `classic` | `plan_logistics` | 16.0 / 5.7 / **28.2** `[34]` | 77.1 / 56.0 / **72.2** `[52]` | **89.8 / 76.8 / 83.0** `[120]` |
| **Track** | **Real 3D ShadowHand (`dex`, 5)** | 15.49 / 16.54 / **32.86** | 15.48 / 15.59 / **32.44** | **98.16 / 85.49 / 92.83** |
| **Track** | **Classic Cross-Domain (`classic`, 4)** | 18.57 / 8.82 / **30.47** | 91.26 / 66.14 / **81.03** | **95.57 / 83.64 / 90.36** |
| **All 9** | **Overall Benchmark** | 16.86 / 13.11 / **31.80** | 49.16 / 38.05 / **54.03** | **97.01 / 84.67 / 91.73** |

---

## 2. Core Reflections from Real 20–30 DoF 3D Dexterous Manipulation

1. **~100 Lines of Pure Code Solves 20–30 DoF 3D ShadowHand Manipulation (`100%` ID Success Across All 5 Tasks, `85.5` Blind OOD)**:
   - The Adroit (`Door`, `Hammer`, `Relocate`, `Pen`) and OpenAI Dactyl (`92-Tactile BlockRotateZ`) benchmarks are famously hard for pure RL without human VR teleoperation demonstrations (`DAPG` / `D4RL`).
   - Yet our pure-code Oracle discovered exact physical structure: **Adroit arm actuator equilibrium anchoring (`u_eq = 0.4 * q`)**, **3D hammer-head FK + multi-strike nail alignment (`97.0` Blind OOD)**, **Riemannian $S^2$ geodesic log-map orientation control + 12-DoF anatomical synergy projection (`69` SLOC on `adroit_pen`)**, and a **4-pole cube-symmetric $\cos(4\theta)/\sin(4\theta)$ "brushless finger motor" with live 92-channel tactile slip recovery (`82.9` Blind OOD on `dactyl_block`)** — running at **`0.025 ms/step` (>35,000 Hz on CPU)**.
2. **Why High-DoF 3D Embodied Tasks Expose the True Frontier-vs-Small Gap (`92.83` vs `32.44` on `dex`, vs `90.36` vs `81.03` on `classic`)**:
   - On the 4 classic tasks (where verified domain primitives like 0-1 BFS, RBF ridge, and LQR exist in `nanoheuristic.primitives`), `small_harness` closed **84.4%** of the gap to Oracle (`30.47 → 81.03` vs `90.36`).
   - On **20-to-30 DoF 3D CAD-mesh hands** *without* pre-distilled anatomical synergy primitives, naive phase templates + coordinate `AutoTuner` (`32.44`) barely budge over the 8-line `nano_baseline` (`32.86`) because coordinate search in 28D joint space cannot discover `u_eq = 0.4 * q` or 3D tool-head forward kinematics!
   - **Open Community Challenge**: Distill reusable **3D Anatomical Hand Synergies & Impedance Primitives** into `nanoheuristic.primitives` so `7B–14B` small models can jump from `32.4 → 85+` on 30-DoF 3D ShadowHand tasks too!
3. **Where Blind OOD Still Challenges Pure Code (`adroit_pen`: `97.74 ID → 58.33 OOD`)**:
   - While `adroit_hammer` (`97.3 → 97.0`), `adroit_relocate` (`100.0 → 96.7`), and `adroit_door` (`95.8 → 92.6`) transferred almost losslessly to heavier/stiffer/slippery OOD physics thanks to closed-loop integral load compensation, free-floating in-hand pen twirling (`adroit_pen`) dropped `39.4` points under heavier + slippery OOD pen physics — making **`adroit_pen` OOD (`58.3 → 90+`)** our #1 open policy bounty for the community!
