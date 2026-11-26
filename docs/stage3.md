# Stage 3: independent PPO

Stage 3 adds a small PyTorch PPO actor-critic. The attacker and defender are trained independently, one at a time, against a fixed Stage 2 baseline opponent. The policy network outputs a categorical distribution over the existing three abstract actions; it does not add or alter environment mechanics.

`RolloutBuffer` stores observations, actions, old log-probabilities, values, rewards, and episode boundaries. GAE-Lambda computes advantages and returns. PPO uses clipped policy ratios, value loss, entropy regularization, gradient clipping, and minibatch updates.

## CPU debugging command

```powershell
cd C:\Users\diksh\OneDrive\Desktop\IMB
python -m pip install -e ".[dev,rl]"
python -m imb.training.train_ppo --config configs/stage3_ppo.yaml --device cpu
```

The short run writes `checkpoints/stage3/attacker_ppo.pt` and TensorBoard event files under `logs/stage3/attacker`. Train the defender independently with the dedicated configuration:

```powershell
python -m imb.training.train_ppo --config configs/stage3_ppo_defender.yaml --device cpu
```

The CLI also supports overrides such as `--role defender --opponent random_attacker` without changing the YAML file.

## TensorBoard

```powershell
tensorboard --logdir logs/stage3
```

Only after the CPU smoke run passes should a CUDA device be selected with `--device cuda`. This implementation intentionally does not include MAPPO, self-play, long training runs, or real-world cyberattack behavior.
