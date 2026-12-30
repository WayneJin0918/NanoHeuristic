# Empirical Reflections on Heuristic Learning: Embodied Manipulation, Evaluation Traps & Small-Model Empowerment

> **Tribute & Acknowledgement:** Inspired by **Jiayi Weng (`@trinkle23897`)**, [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) ([`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets)).

---

## 1. Complete 8-Task × 3-Tier Blind OOD Matrix

Every optimization run was **strictly locked to `--id-only`**. No policy ever observed OOD seeds, OOD friction/mass/noise, broken color shortcuts, or OOD socket calibration errors during synthesis or `AutoTuner` coordinate search.

| Track | Task | `nano_baseline` (14.4 SLOC) | `small_harness` (34.8 SLOC) | `oracle_xhigh` (112.9 SLOC) |
| :---: | :--- | :---: | :---: | :---: |
| `dex` | `dex_inhand_rotate` | ID 12.1 / OOD 5.3 / **NH 26.6** | **ID 100 / OOD 90.2 / NH 95.6** | ID 100 / OOD 83.1 / **NH 92.4** |
| `dex` | `dex_tactile_grasp` | ID 62.2 / OOD 33.3 / **NH 56.7** | **ID 100 / OOD 83.2 / NH 92.5** | ID 100 / *OOD 2.0* / **NH 55.9** |
| `dex` | `dex_pusht` | ID 10.2 / OOD 8.7 / **NH 27.5** | ID 31.2 / OOD 22.1 / **NH 40.9** | **ID 90.7 / OOD 80.8 / NH 88.1** |
| `dex` | `dex_bimanual_handover` | ID 88.9 / OOD 45.0 / **NH 71.4** | ID 92.6 / OOD 91.3 / **NH 93.5** | **ID 95.8 / OOD 95.2 / NH 96.3** |
| `classic` | `control_pendulum` | ID 1.3 / OOD 1.0 / **NH 20.9** | ID 91.3 / OOD 64.6 / **NH 81.0** | **ID 93.9 / OOD 85.1 / NH 91.2** |
| `classic` | `vision_shapetex` | ID 56.9 / OOD 28.5 / **NH 52.8** | ID 96.7 / OOD 59.0 / **NH 80.0** | **ID 98.6 / OOD 77.7 / NH 89.5** |
| `classic` | `game_hexgrid` | ID 0.0 / OOD 0.0 / **NH 20.0** | ID 100 / OOD 85.0 / **NH 91.2** | **ID 100 / OOD 95.0 / NH 97.8** |
| `classic` | `plan_logistics` | ID 16.0 / OOD 5.7 / **NH 28.2** | ID 77.1 / OOD 56.0 / **NH 72.2** | **ID 89.8 / OOD 76.8 / NH 83.1** |
| **Summary** | **Dex Track (4 Tasks)** | ID 43.33 / OOD 23.06 / **NH 45.54** | ID 80.94 / **OOD 71.71** / **NH 80.60** | **ID 96.59** / OOD 65.27 / **NH 83.18** |
| **Summary** | **Classic Track (4 Tasks)** | ID 18.57 / OOD 8.82 / **NH 30.47** | ID 91.26 / OOD 66.14 / **NH 81.10** | **ID 95.57 / OOD 83.64 / NH 90.36** |
| **Summary** | **Overall (All 8 Tasks)** | ID 30.95 / OOD 15.94 / **NH 38.01** | ID 86.10 / OOD 68.92 / **NH 80.85** | **ID 96.08 / OOD 74.45 / NH 86.77** |

---

## 2. Five Key Lessons for Heuristic Learning Research

### Lesson 1: Pure Code Solves Contact-Rich Dexterous Manipulation (`Push-T`, `In-Hand Gaiting`, `Compliant Peg-in-Hole`) at `<0.09 ms` CPU
Modern robotics often assumes contact-rich non-prehensile tasks like **Push-T** or multi-finger in-hand gaiting require large Diffusion Policies or billions of PPO steps. Our experiments confirm Jiayi Weng's thesis in embodied manipulation:
- On **`dex_pusht`**, the Oracle synthesized a **112-line pure-NumPy controller** (precomputed 72-angle unobstructed 4-disk contact bank + online damping/inertia ID + coasting Lyapunov-rate contact MPC + collision-free orbiting) reaching **`90.65` ID and `80.77` blind OOD** across `±165°` inverted poses at **`0.088 ms/step` (>11,000 Hz on CPU)**.
- On **`dex_inhand_rotate`**, a **27-line 3-phase cyclic finger gaiting heuristic** achieved **`100.0` ID and `90.15` blind OOD** under slippery $\mu=0.52$ friction and eccentric CoM gravity torque at **`0.012 ms/step`**.
- On **`dex_bimanual_handover`**, adding chamfer-force lateral admittance + 1D expanding cow-path search eliminated the `+43.88` dead-reckoning OOD collapse (`45.00 → 95.15` blind OOD).

### Lesson 2: Even Frontier Oracles Fall into the "Over-Engineering Goodhart Trap" (`100.00 ID → 2.01 OOD`)
Look at `dex_tactile_grasp` — the single most revealing result in our entire benchmark:
- The Frontier Oracle (`Gemini Neon XHigh`) iterated on ID (`tactile noise = 0.004`) until it achieved a **flawless `100.00 / 100` (`16/16` zero crush, zero drop)** using a sophisticated 108-line 2-point secant zero-crossing estimator and 2-step micro-slip gate.
- On **blind OOD** (`tactile noise = 0.012` + tighter fragile crush window), that razor-sharp 108-line estimator **catastrophically misfired, collapsing to `2.01 / 100` (`GenGap = +97.99`)**!
- Meanwhile, `small_harness` — a **30-line simple stiffness-ratio cap + proportional slip integrator** — scored **`99.99` ID and `83.23` blind OOD (`NH = 92.45` vs Oracle's `55.90`)**!
- **Implication**: Simpler heuristics ("Nano" parsimony) carry a massive structural inductive bias toward noise robustness. An HL benchmark without blind OOD noise/physics shift would have crowned the 108-line `100.00` policy and missed its total fragility!

### Lesson 3: The Prose-Hint Paradox vs. Verified Primitives for Small Models
In our controlled `Flash-Lite` ablation on the classic suite:
- Bare scalar ID feedback (`small_raw`): `36.87`
- Prose hints (`HeuristicKit` text alone): **`32.65` (−4.22 regression!)** because from-scratch code generation has no gradient basin to forgive a single flipped physics sign.
- **Verified Nano Primitives (`nanoheuristic.primitives`) + Derivative-Free `AutoTuner`**: **`80.85` across all 8 tasks** in `34.8` average SLOC — proving that small models thrive when composing verified operators while leaving continuous constants to derivative-free search.

### Lesson 4: Where Frontier Models Still Outshine Small Scaffolds (`dex_pusht`: `88.1` vs `40.9`)
When a task requires **multi-modal geometric switching** (like `dex_pusht`, where pushing the stem vs. left crossbar wing vs. right crossbar wing changes torque sign discontinuously, or `plan_logistics` multi-hop charger relays), tuning 4 scalar parameters on a single smooth primitive (`40.9`) is not enough — the agent must synthesize **discrete multi-contact planning / online system ID (`88.1`)**. Closing this structural-synthesis gap for small models is our #1 open community challenge (`Track B` in [`ROADMAP.md`](ROADMAP.md)).
