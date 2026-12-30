# NanoHeuristic Community Roadmap & Open Bounties

> Built in tribute to **Jiayi Weng (`@trinkle23897`)** — [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) · [`Trinkle23897/beating-neural-nets`](https://github.com/Trinkle23897/beating-neural-nets).

Start from our **~14-SLOC average `nano_baseline`** (`nanoheuristic/solutions/baseline/`) and climb any of the three community tracks!

## Track A: Beat the Baseline & Challenge the Oracle (`--track dex` & `--track classic`)
- [ ] **`dex_inhand_rotate`**: Reach `>96.0` OOD under slippery friction ($\mu \approx 0.52$), eccentric CoM gravity torque, and wrist shake in `<= 40 SLOC`.
- [ ] **`dex_tactile_grasp`**: Reach `>95.0` OOD with **0% crush rate & 0% drop rate** across unseen ultra-fragile + heavy-oily objects.
- [ ] **`dex_pusht`**: Beat our non-prehensile Push-T ceiling (`>85.0` OOD on `±165°` inverted initial T-block poses with shifted CoM) in `<0.2 ms/step`.
- [ ] **`dex_bimanual_handover`**: Reach `>96.0` OOD under `±40mm` socket calibration offsets via active chamfer/spiral compliance.
- [ ] **Classic 4-Task Suite (`control_pendulum`, `vision_shapetex`, `game_hexgrid`, `plan_logistics`)**: Push Overall `classic` OOD past `88.0+` with `<= 80` avg SLOC.

## Track B: Small-Model HL Optimizers (`7B–14B` Empowerment)
- [ ] **Domain-Randomized ID `AutoTuner`**: Perturb physics/thresholds inside ID tuning so derivative-free coordinate search stops shrinking safety margins (fixing the AutoTuner Overfitting Trap!).
- [ ] **Open-Weight Small-Model Leaderboard**: Benchmark `Qwen2.5-Coder-7B`, `DeepSeek-Coder-Lite`, `Gemma-3-12B` on all 8 tasks under Raw vs `NanoHeuristic` Primitives.
- [ ] **Automated Oracle-to-Primitive Distillation**: Extract reusable pure-NumPy operators automatically from frontier agent trajectories.

## Track C: New 1-File Embodied & Dexterous Tasks (`@register_task`)
- [ ] **`dex_pen_spin`**: 4-finger dynamic pen spinning with momentum conservation & finger-gait catch.
- [ ] **`dex_cable_route`**: Deformable 1D elastic cable routing through 3 clips without snagging.
- [ ] **`dex_bimanual_fold`**: Quasi-static 2D mesh cloth corner alignment & folding.
- [ ] **`dex_nut_thread`**: Cross-thread-safe bolt alignment & multi-turn threading with torque spike reflex.
