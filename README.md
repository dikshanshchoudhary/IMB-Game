# IMB — Competitive Pursuit-Evasion Cybersecurity Simulator

IMB is a research-oriented, abstract cybersecurity pursuit-evasion simulator. It models attacker and defender decisions over a generated graph without implementing real-world exploitation, credential theft, malware, persistence, or scanning.

## Current status

Stages 1–4 are implemented: topology generation, partial observations, abstract actions, rewards, baseline agents, independent PPO, CTDE MAPPO, checkpointing, evaluation, and TensorBoard logging. MAPPO-vs-PPO performance remains an empirical research question.

## Setup

```powershell
python -m pip install -e ".[dev]"
pytest -q
python -m imb.environment.smoke_test
python -m imb.evaluation.run_baselines --episodes 25 --seed 1000 --output-dir reports/stage2
python -m imb.training.train_mappo --config configs/stage4_mappo.yaml --device cpu
```

If `python` is not the configured interpreter, use the absolute interpreter selected by VS Code/Pylance.

## Layout

```text
imb/          environment, baseline agents, and evaluation packages
algorithms/   PPO and MAPPO implementations
training/     training loops and configuration loaders
configs/      reproducible YAML configurations
tests/        unit and validation tests
docs/         research and implementation notes
```

## Safety boundary

All cybersecurity mechanics are abstract: nodes have labels and risk values, movement is graph traversal, alerts are simulated signals, and containment changes graph availability. No real hosts, protocols, credentials, payloads, or operational evasion techniques are represented.
