# Stage 7: Streamlit and Plotly dashboard

Stage 7 adds a research-oriented dashboard in `visualization/dashboard.py`. It composes existing IMB environment, Stage 5 experiment, Stage 6 report, PPO, and MAPPO checkpoint logic instead of duplicating simulator mechanics.

The dashboard provides:

- overview of the research system;
- seeded simulation controls;
- Plotly abstract topology visualization;
- random, rule-based, PPO, and MAPPO agent selection;
- outcome and return metrics;
- Stage 5/6 report comparison with Plotly charts;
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
