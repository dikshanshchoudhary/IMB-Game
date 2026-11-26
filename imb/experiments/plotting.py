"""Matplotlib plots for Stage 5 experiment outputs."""

from pathlib import Path

import matplotlib.pyplot as plt

from .stage5 import ExperimentResult


def plot_summary(result: ExperimentResult, output_path: str | Path) -> None:
    summaries = result.summaries()
    labels = [f"{row['scenario']}\n{row['attacker_policy']} vs\n{row['defender_policy']}" for row in summaries]
    success = [row["attacker_success_rate"] for row in summaries]
    containment = [row["containment_rate"] for row in summaries]
    positions = list(range(len(labels)))
    figure, axis = plt.subplots(figsize=(max(10, len(labels) * 1.2), 6))
    axis.bar([position - 0.2 for position in positions], success, width=0.4, label="attacker success")
    axis.bar([position + 0.2 for position in positions], containment, width=0.4, label="defender containment")
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Rate")
    axis.set_title("IMB Stage 5 robustness comparison")
    axis.set_xticks(positions, labels, rotation=60, ha="right")
    axis.legend()
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
