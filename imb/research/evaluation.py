"""Independent multi-seed evaluation, ablations, and machine-readable reports."""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from imb.experiments.stage5 import ExperimentRow, PolicyFactory, Scenario, _episode
from .statistics import bootstrap_mean_ci, paired_permutation_test, wilson_interval


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    episodes_per_seed: int = 5
    bootstrap_samples: int = 5000
    confidence: float = 0.95
    seed: int = 2026


@dataclass(frozen=True, slots=True)
class ResearchResult:
    rows: list[ExperimentRow]
    summaries: list[dict[str, Any]]
    comparisons: list[dict[str, Any]]
    assumptions: list[str]

    def write(self, output_dir: str | Path) -> None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        rows = [asdict(row) for row in self.rows]
        (destination / "episodes.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        (destination / "summaries.json").write_text(json.dumps(self.summaries, indent=2), encoding="utf-8")
        (destination / "comparisons.json").write_text(json.dumps(self.comparisons, indent=2), encoding="utf-8")
        (destination / "statistical_assumptions.md").write_text("# Statistical assumptions\n\n" + "\n".join(f"- {assumption}" for assumption in self.assumptions) + "\n", encoding="utf-8")
        with (destination / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (destination / "summaries.csv").open("w", newline="", encoding="utf-8") as handle:
            fields = list(self.summaries[0])
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.summaries)


def _metric(row: ExperimentRow, metric: str) -> float:
    if metric == "attacker_success":
        return float(row.outcome == "attacker_success")
    if metric == "defender_containment":
        return float(row.contained)
    if metric == "detection":
        return float(row.detected)
    if metric == "zero_sum_return":
        return row.attacker_return - row.defender_return
    return float(getattr(row, metric))


def _summary(rows: list[ExperimentRow], config: EvaluationConfig) -> dict[str, Any]:
    seed_groups: dict[int, list[ExperimentRow]] = {}
    for row in rows:
        seed_groups.setdefault(row.seed, []).append(row)
    seed_returns = [float(np.mean([_metric(row, "zero_sum_return") for row in group])) for group in seed_groups.values()]
    seed_success = [float(np.mean([_metric(row, "attacker_success") for row in group])) for group in seed_groups.values()]
    return_mean, return_low, return_high = bootstrap_mean_ci(seed_returns, config.confidence, config.bootstrap_samples, config.seed)
    success_mean, success_low, success_high = bootstrap_mean_ci(seed_success, config.confidence, config.bootstrap_samples, config.seed + 1)
    successes = sum(row.outcome == "attacker_success" for row in rows)
    containments = sum(row.contained for row in rows)
    _, wilson_success_low, wilson_success_high = wilson_interval(successes, len(rows), config.confidence)
    _, wilson_containment_low, wilson_containment_high = wilson_interval(containments, len(rows), config.confidence)
    first = rows[0]
    return {"scenario": first.scenario, "split": first.split, "attacker_policy": first.attacker_policy, "defender_policy": first.defender_policy, "episodes": len(rows), "seeds": len(seed_groups), "zero_sum_return_mean": return_mean, "zero_sum_return_ci_low": return_low, "zero_sum_return_ci_high": return_high, "attacker_success_rate": success_mean, "attacker_success_ci_low": success_low, "attacker_success_ci_high": success_high, "attacker_success_wilson_low": wilson_success_low, "attacker_success_wilson_high": wilson_success_high, "containment_rate": containments / len(rows), "containment_wilson_low": wilson_containment_low, "containment_wilson_high": wilson_containment_high, "mean_steps": float(np.mean([row.steps for row in rows]))}


def evaluate_policies(scenarios: list[Scenario], matchups: list[tuple[str, PolicyFactory, str, PolicyFactory]], config: EvaluationConfig | None = None, seeds: list[int] | None = None) -> ResearchResult:
    """Run the independent research evaluation matrix.

    Seeds are the independent clusters. Multiple episodes per seed estimate
    within-seed stochasticity, while confidence intervals resample seed means.
    """
    config = config or EvaluationConfig()
    if config.episodes_per_seed <= 0:
        raise ValueError("episodes_per_seed must be positive")
    seeds = seeds or [config.seed + index for index in range(5)]
    rows: list[ExperimentRow] = []
    for scenario_index, scenario in enumerate(scenarios):
        for matchup_index, (_, attacker_factory, _, defender_factory) in enumerate(matchups):
            for seed_index, base_seed in enumerate(seeds):
                for episode_index in range(config.episodes_per_seed):
                    episode_seed = base_seed + scenario_index * 100000 + matchup_index * 10000 + episode_index
                    episode_row = _episode(attacker_factory(), defender_factory(), scenario, episode_seed)
                    rows.append(ExperimentRow(base_seed, episode_row.scenario, episode_row.split, episode_row.attacker_policy, episode_row.defender_policy, episode_row.outcome, episode_row.steps, episode_row.attacker_return, episode_row.defender_return, episode_row.detected, episode_row.contained))
    groups: dict[tuple[str, str, str], list[ExperimentRow]] = {}
    for row in rows:
        groups.setdefault((row.scenario, row.attacker_policy, row.defender_policy), []).append(row)
    summaries = [_summary(group, config) for group in groups.values()]
    comparisons: list[dict[str, Any]] = []
    for scenario in scenarios:
        scenario_groups = {(row.attacker_policy, row.defender_policy): group for (name, _, _), group in groups.items() if name == scenario.name for row in group}
        if len(scenario_groups) >= 2:
            reference_key = sorted(scenario_groups)[0]
            reference_by_seed = {row.seed: np.mean([_metric(item, "zero_sum_return") for item in scenario_groups[reference_key] if item.seed == row.seed]) for row in scenario_groups[reference_key]}
            for candidate_key, candidate_rows in scenario_groups.items():
                if candidate_key == reference_key:
                    continue
                candidate_by_seed = {row.seed: np.mean([_metric(item, "zero_sum_return") for item in candidate_rows if item.seed == row.seed]) for row in candidate_rows}
                matched = sorted(set(reference_by_seed) & set(candidate_by_seed))
                if matched:
                    test = paired_permutation_test([reference_by_seed[seed] for seed in matched], [candidate_by_seed[seed] for seed in matched], config.bootstrap_samples, config.seed)
                    comparisons.append({"scenario": scenario.name, "reference": reference_key, "candidate": candidate_key, "metric": "zero_sum_return", **test})
    assumptions = ["Seed-level means are treated as the independent units; episodes within a seed are not independent for confidence intervals.", "Bootstrap intervals are percentile intervals and require seeds to be representative of the intended randomization distribution.", "Wilson intervals describe binomial outcome uncertainty and do not correct for dependence across scenario conditions.", "Paired sign-flip permutation tests assume exchangeability of methods within matched seeds; p-values are two-sided and exploratory.", "Multiple comparisons are reported without silently applying a correction; users should pre-register a primary comparison or apply Holm/FDR externally.", "Short smoke runs are engineering validation only and must not be presented as research evidence."]
    return ResearchResult(rows, summaries, comparisons, assumptions)
