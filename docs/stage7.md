# Stage 7: Streamlit and Plotly dashboard

Stage 7 adds a research-oriented dashboard in `visualization/dashboard.py`. It composes existing IMB environment, Stage 5 experiment, Stage 6 report, PPO, and MAPPO checkpoint logic instead of duplicating simulator mechanics.

The dashboard provides:

- overview of the research system;
- sidebar navigation with a branded research-console layout;
- seeded simulation controls grouped into topology, resource, and agent settings;
- Plotly abstract topology visualization;
- random, rule-based, PPO, and MAPPO agent selection;
- outcome and return metrics;
- per-step reward and state-transition trace tables;
- Stage 5/6 report comparison with scenario and policy-pair filters;
- local checkpoint metadata inspection.

It never connects to real networks, scans hosts, executes payloads, or interprets real infrastructure.

## Install and test

```powershell
cd C:\Users\diksh\OneDrive\Desktop\IMB
python -m pip install -e ".[dev,rl,dashboard]"
python -m pytest -q
```

## Launch

```powershell
streamlit run visualization/dashboard.py
```

The dashboard reads local artifacts under `reports/` and `checkpoints/`. Run Stage 5 or Stage 6 first to populate experiment comparison views. The simulation tab can run without reports or checkpoints using the random and rule-based agents.

## Google Colab training

Use [imb_colab_training.ipynb](../notebooks/imb_colab_training.ipynb) as the execution wrapper for the repository's existing PPO, MAPPO, evaluation, TensorBoard, and artifact-export commands. CPU is sufficient for the first smoke run; GPU is recommended only for longer neural-network experiments after the CPU tests pass. The notebook does not replace repository implementation files.
