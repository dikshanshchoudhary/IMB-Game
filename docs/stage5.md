# Stage 5: competitive adaptation and robustness

Stage 5 adds an experiment layer rather than changing the abstract simulator. It evaluates fixed policies over multiple seeds and conditions:

- self-play/opponent-pool scheduling through `OpponentPool`;
- sparse and dense abstract topologies;
- scarce versus nominal action budgets;
- limited, nominal, and wider local observation radii;
- baseline, PPO-checkpoint, and MAPPO-checkpoint policy factories;
- per-episode outcomes, returns, detection, containment, and episode length;
- JSON, CSV, and rate plots.

The default scenarios keep `num_nodes` fixed because the existing one-hot observation width depends on it. This tests topology-density and partial-observation generalization without silently changing network input dimensions. Size-generalization experiments should use a separately designed observation encoder and are not claimed here.

Self-play is not treated as inherently beneficial. The framework is intended to test improvement, overfitting, instability, generalization, and opponent sensitivity across repeated seeds. A single short run is a smoke test, not a research result.

## Run a small robustness suite

```powershell
cd C:\Users\diksh\OneDrive\Desktop\IMB
python -m pytest -q
python -m imb.experiments.run_stage5 --episodes 3 --seed 1000 --output-dir reports/stage5
```

Outputs:

- `reports/stage5/episodes.json`
- `reports/stage5/episodes.csv`
- `reports/stage5/summaries.json`
- `reports/stage5/robustness_rates.png`

## Compare saved PPO and MAPPO policies

```powershell
python -m imb.experiments.run_stage5 `
  --episodes 5 `
  --seed 1000 `
  --output-dir reports/stage5/checkpoint_comparison `
  --ppo-attacker-checkpoint checkpoints/stage3/attacker_ppo.pt `
  --ppo-defender-checkpoint checkpoints/stage3/defender_ppo.pt `
  --mappo-checkpoint checkpoints/stage4/mappo.pt
```

For Colab, copy the repository to `/content/IMB`, install `.[dev,rl]`, run the CPU smoke suite first, then use a small number of seeds on CUDA if available. Do not infer superiority from one seed or one topology.
