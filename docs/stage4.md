# Stage 4: centralized-training/decentralized-execution MAPPO

Stage 4 adds a two-agent MAPPO pipeline while preserving Stage 3 independent PPO. Each role has its own decentralized categorical actor. During execution, an actor receives only its existing local observation and emits one of the existing abstract actions. During training, a centralized critic receives the concatenated attacker and defender observations and estimates one value per role. This is centralized training with decentralized execution (CTDE); the critic is not used to choose actions.

The joint rollout buffer stores both local observations, both actions and log-probabilities, both rewards, the joint done flag, and the centralized values. GAE is computed separately for attacker and defender. The actor objective averages clipped PPO losses across the two actors, while the centralized critic is optimized against both return targets.

MAPPO is not assumed to outperform PPO. The evaluator records MAPPO-vs-baseline and, when both Stage 3 checkpoints are supplied, PPO-vs-PPO comparison returns. Repeated-seed experiments should compare confidence intervals and outcome rates, not one short smoke run.

## Short CPU validation

```powershell
cd C:\Users\diksh\OneDrive\Desktop\IMB
python -m pip install -e ".[dev,rl]"
python -m pytest -q
python -m imb.training.train_mappo --config configs/stage4_mappo.yaml --device cpu
```

This writes `checkpoints/stage4/mappo.pt` and TensorBoard events under `logs/stage4/mappo`. The smoke configuration uses 512 environment steps, 32-unit networks, and five evaluation episodes.

## Compare with Stage 3 PPO checkpoints

First create the Stage 3 checkpoints using the commands in `docs/stage3.md`, then run:

```powershell
python -m imb.training.train_mappo `
  --config configs/stage4_mappo.yaml `
  --device cpu `
  --ppo-attacker-checkpoint checkpoints/stage3/attacker_ppo.pt `
  --ppo-defender-checkpoint checkpoints/stage3/defender_ppo.pt
```

For Colab, clone/copy the repository into `/content/IMB`, install `.[dev,rl]`, use `--device cuda` only after the CPU command passes, and keep `total_steps` small while debugging. No long GPU run is part of Stage 4 validation.

## TensorBoard

```powershell
tensorboard --logdir logs/stage4
```
