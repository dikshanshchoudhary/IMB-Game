# IMB architecture

IMB is a modular, abstract, two-agent pursuit-evasion simulator. The architecture separates simulation mechanics, policy implementations, optimization, experiments, research statistics, and presentation. The dashboard and Colab notebook call these modules rather than reimplementing them.

```text
IMBConfig -> IMBEnv -> observations/actions/rewards/termination
                |-> agents.baselines
                |-> algorithms.ppo
                |-> algorithms.mappo
                |-> experiments.stage5 -> research.evaluation -> CSV/JSON/PNG
                `-> visualization.dashboard
```

Boundaries:

- `imb/environment/` owns world transitions.
- `imb/agents/` owns observation-only non-learning policies.
- `imb/algorithms/` owns neural networks, buffers, updates, and checkpoints.
- `imb/training/` owns rollout collection and YAML configuration.
- `imb/experiments/` owns scenarios, opponent pools, and checkpoint adapters.
- `imb/research/` owns statistical aggregation and report generation.
- `visualization/` owns Streamlit/Plotly presentation and local artifact inspection.
- `tests/` verifies each boundary without real network access.

New simulator mechanics belong in `imb/environment/` with config fields, tests, and documentation. New algorithms must save architecture metadata. New metrics must state their unit of analysis and assumptions. UI code should consume existing APIs rather than duplicate simulator logic.

Seeds are passed to environment resets and policy RNGs. Training additionally seeds Python, NumPy, and PyTorch. GPU nondeterminism may remain unless a study explicitly enables deterministic PyTorch settings.
