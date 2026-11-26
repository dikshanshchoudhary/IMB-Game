# Stage 6: rigorous research evaluation

Stage 6 is independently executable through `imb.research.run_stage6`. It evaluates random, rule-based, PPO, and MAPPO policy pairs over repeated seeds and multiple scenarios. PPO and MAPPO are included when checkpoint paths are supplied; random and rule-based policies are always available.

## Statistical protocol

- The independent unit is the random seed. Episodes within a seed are averaged before confidence intervals are computed.
- Mean zero-sum return uses a percentile bootstrap over seed-level means.
- Binary outcome rates are reported with Wilson score intervals.
- Matched policy comparisons use a two-sided paired sign-flip permutation test over seed-level means.
- The analysis reports exploratory p-values without silently correcting multiple comparisons. A publication study should preregister one primary comparison or apply Holm/FDR correction.
- The procedures assume representative independent seeds and exchangeability under the paired null. They do not establish causality.

## Run the smoke evaluation

```powershell
cd C:\Users\diksh\OneDrive\Desktop\IMB
python -m pytest -q
python -m imb.research.run_stage6 --seeds 2 --episodes-per-seed 2 --bootstrap-samples 500 --output-dir reports/stage6_smoke
```

Outputs include `episodes.csv`, `summaries.csv`, `comparisons.json`, `statistical_assumptions.md`, `zero_sum_return_ci.png`, and `outcome_rates.png`.

## Run with PPO and MAPPO checkpoints

```powershell
python -m imb.research.run_stage6 `
  --seeds 10 `
  --episodes-per-seed 20 `
  --bootstrap-samples 10000 `
  --output-dir reports/stage6_full `
  --ppo-attacker-checkpoint checkpoints/stage3/attacker_ppo.pt `
  --ppo-defender-checkpoint checkpoints/stage3/defender_ppo.pt `
  --mappo-checkpoint checkpoints/stage4/mappo.pt
```

The checkpoint factories infer the compatible node count from checkpoint metadata. Do not mix checkpoints trained with different observation widths in one comparison. For Colab, install `.[dev,rl]`, run the smoke command on CPU, then increase seeds/episodes and use `--device cuda` only for policy inference if desired. The evaluator itself never fabricates missing results or fills absent checkpoint conditions.
