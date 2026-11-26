# Experiments and evaluation methodology

Stages 2–6 provide baseline tournaments, independent PPO, MAPPO, self-play/opponent pools, robustness scenarios, and multi-seed statistical evaluation. Stage 7 exposes their artifacts in the dashboard.

Default robustness scenarios keep node count fixed so policy input widths remain compatible while varying topology density, budgets, and observation radius. Checkpoint-based evaluation infers node count from checkpoint metadata. Changing node count requires retraining or an encoder designed for variable sizes.

Seeds are the independent clusters. Multiple episodes per seed estimate environment stochasticity; intervals resample seed-level means. The primary continuous metric is zero-sum return (`attacker_return - defender_return`); secondary metrics are success, containment, detection, and episode length. Binary rates use Wilson intervals. Matched seed-level differences use a two-sided sign-flip permutation test.

Use preregistered primary endpoints and a multiple-comparison policy for publication. Ablations should keep seeds and episode counts identical across conditions. Preserve configs, source revision, package versions, seeds, checkpoint metadata, raw CSV, aggregate JSON, plots, and assumptions.
