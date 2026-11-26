"""Publication-style figures for Stage 6 summaries."""

from pathlib import Path

import matplotlib.pyplot as plt

from .evaluation import ResearchResult


def plot_research_results(result: ResearchResult, output_dir: str | Path) -> None:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    summaries = result.summaries
    labels = [f"{row['scenario']}\n{row['attacker_policy']} vs\n{row['defender_policy']}" for row in summaries]
    means = [row["zero_sum_return_mean"] for row in summaries]
    lower = [row["zero_sum_return_mean"] - row["zero_sum_return_ci_low"] for row in summaries]
    upper = [row["zero_sum_return_ci_high"] - row["zero_sum_return_mean"] for row in summaries]
    figure, axis = plt.subplots(figsize=(max(10, len(labels) * 1.1), 6))
    axis.errorbar(range(len(labels)), means, yerr=[lower, upper], fmt="o", capsize=4, color="#1f4e79")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("Zero-sum return (mean ± bootstrap CI)")
    axis.set_title("IMB Stage 6 multi-seed evaluation")
    axis.set_xticks(range(len(labels)), labels, rotation=65, ha="right")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination / "zero_sum_return_ci.png", dpi=300)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(max(10, len(labels) * 1.1), 6))
    success = [row["attacker_success_rate"] for row in summaries]
    containment = [row["containment_rate"] for row in summaries]
    axis.bar([index - 0.2 for index in range(len(labels))], success, width=0.4, label="attacker success")
    axis.bar([index + 0.2 for index in range(len(labels))], containment, width=0.4, label="defender containment")
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Rate")
    axis.set_title("Outcome rates across scenarios and policy pairs")
    axis.set_xticks(range(len(labels)), labels, rotation=65, ha="right")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination / "outcome_rates.png", dpi=300)
    plt.close(figure)
