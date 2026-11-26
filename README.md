# IMB — Competitive Pursuit-Evasion Cybersecurity Simulator

IMB is a research-oriented, abstract cybersecurity pursuit-evasion simulator. It models attacker and defender decisions over a generated graph without implementing real-world exploitation, credential theft, malware, persistence, or scanning.

## Current status

Stage 1 and Stage 2 are implemented: topology generation, environment state, partial observations, typed action spaces, rewards, termination, seeding, configuration, baseline agents, tournament evaluation, and reports. Learning algorithms remain intentionally deferred.

## Setup

```powershell
python -m pip install -e ".[dev]"
pytest -q
python -m imb.environment.smoke_test
python -m imb.evaluation.run_baselines --episodes 25 --seed 1000 --output-dir reports/stage2
```

If `python` is not the configured interpreter, use the absolute interpreter selected by VS Code/Pylance.

## Layout

```text
imb/          environment, baseline agents, and evaluation packages
configs/      reproducible YAML configurations
tests/        unit and validation tests
docs/         research and implementation notes
```

## Safety boundary

All cybersecurity mechanics are abstract: nodes have labels and risk values, movement is graph traversal, alerts are simulated signals, and containment changes graph availability. No real hosts, protocols, credentials, payloads, or operational evasion techniques are represented.
