# Stage 2: baseline agents and comparison

Stage 2 adds four observation-only policies: uniform random attacker/defender policies and deterministic rule-based policies. The rule-based attacker selects the environment's abstract `APPROACH_TARGET` primitive while it has budget and otherwise waits. The rule-based defender monitors until the observation's detection flag is set, then selects abstract containment. Neither policy reads hidden topology, target identity, or `WorldState`.

The tournament evaluates four attacker/defender pairings with independent episode seeds. It stores per-episode metrics in JSON and CSV and writes a Markdown comparison table. These are descriptive baselines only; the report must not be interpreted as evidence for the research hypotheses.

## Commands

```powershell
cd C:\Users\diksh\OneDrive\Desktop\IMB
python -m pytest -q
python -m imb.evaluation.run_baselines --episodes 25 --seed 1000 --output-dir reports/stage2
```

Outputs are written to `reports/stage2/`: `baseline_results.json`, `episode_metrics.csv`, and `comparison.md`. Neural networks, PPO, MAPPO, and real-world cybersecurity mechanics are intentionally out of scope for this stage.
