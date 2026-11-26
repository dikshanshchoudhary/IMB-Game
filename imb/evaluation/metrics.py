"""Episode-level metrics and aggregate summaries."""

from dataclasses import asdict, dataclass
from statistics import mean, stdev
from typing import Any


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    seed: int
    attacker_policy: str
    defender_policy: str
    outcome: str
    steps: int
    attacker_return: float
    defender_return: float
    attacker_budget_remaining: int
    defender_budget_remaining: int
    detected: bool
    contained: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_metrics(episodes: list[EpisodeMetrics]) -> dict[str, Any]:
    """Return reproducible summary statistics for one matchup."""
    if not episodes:
        raise ValueError("cannot aggregate an empty episode list")
    outcome_counts: dict[str, int] = {}
    for episode in episodes:
        outcome_counts[episode.outcome] = outcome_counts.get(episode.outcome, 0) + 1

    def summary(values: list[float]) -> dict[str, float]:
        return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}

    return {
        "attacker_policy": episodes[0].attacker_policy,
        "defender_policy": episodes[0].defender_policy,
        "episodes": len(episodes),
        "outcomes": outcome_counts,
        "attacker_returns": summary([e.attacker_return for e in episodes]),
        "defender_returns": summary([e.defender_return for e in episodes]),
        "steps": summary([float(e.steps) for e in episodes]),
        "containment_rate": sum(e.contained for e in episodes) / len(episodes),
        "attacker_success_rate": sum(e.outcome == "attacker_success" for e in episodes) / len(episodes),
        "detection_rate": sum(e.detected for e in episodes) / len(episodes),
    }
