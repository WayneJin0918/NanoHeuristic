# MiniHeuristic Community Roadmap & Open Challenges

We welcome community PRs across three open research tracks:

## Track A: Beat the Oracle (Pure-Code Policies)
- [ ] **`control_pendulum`**: Reach `>92.0` OOD under 2× sensor noise + wind gusts + `+25%` pole mass/length shift with `<0.15 ms/step` and `<= 90 SLOC`.
- [ ] **`vision_shapetex`**: Reach `>90.0%` OOD accuracy under unseen rotations and broken color shortcuts (zero NN, zero GD) in `<0.5 ms/sample`.
- [ ] **`game_hexgrid`**: Reach `>=95.0%` OOD win rate against `tactical_strong` with perturbed openings in `<3.0 ms/move` using electrical-resistance / two-distance + virtual connections.
- [ ] **`plan_logistics`**: Reach `>92.0` OOD on 18×18 fog-of-war tight-battery maps via dynamic regret-insertion / rollout planning.

## Track B: Close the Small-Model Gap (HL Optimizers)
- [ ] **Local Open-Weight Small Models (`7B / 14B / 32B`)**: Benchmark `Qwen2.5-Coder-7B`, `DeepSeek-Coder-V2-Lite`, `Gemma-3-12B` under Raw vs MiniHeuristic Harness.
- [ ] **MAP-Elites + AST Crossover**: Combine the best perception module from Candidate A with the best classifier/search module from Candidate B automatically.
- [ ] **Distilled Trace-to-Rule Compilers**: Automatically mine Oracle failure-resolution traces into compact `HeuristicKit` cards for small models.
- [ ] **Anti-Overfitting Regularizers for HL**: Bootstrap/sub-seed cross-validation inside `AutoTuner` so derivative-free tuning never overfits dev seeds.

## Track C: New "HL-Breaker" Downstream Tasks
- [ ] **`Audio-MorseNoise`**: Non-neural signal decoding under non-stationary burst noise & pitch drift.
- [ ] **`Control-QuadRotor2D`**: Underactuated 2D quadrotor obstacle slalom with wind shear.
- [ ] **`Game-Othello6x6` / `MiniGo-5x5`**: Self-play pattern-table + MCTS without neural nets.
- [ ] **`Code-SQLOpt`**: Heuristic query-plan optimizer evaluated on unseen schema distributions.
