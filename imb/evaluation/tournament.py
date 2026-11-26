"""Seeded baseline tournament execution and report serialization."""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from imb.agents.base import Policy
from imb.environment import IMBConfig, IMBEnv

from .metrics import EpisodeMetrics, aggregate_metrics


PolicyFactory = Callable[[], Policy]


@dataclass(frozen=True, slots=True)
class Matchup:
    attacker_name: str
    attacker_factory: PolicyFactory
    defender_name: str
    defender_factory: PolicyFactory


@dataclass(frozen=True, slots=True)
class TournamentResult:
    episodes: list[EpisodeMetrics]
    summaries: list[dict[str, object]]

    def to_dict(self) -> dict[str, object]:
        return {"episodes": [asdict(e) for e in self.episodes], "summaries": self.summaries}

    def write_json(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def write_csv(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        rows = [asdict(e) for e in self.episodes]
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def write_markdown(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# IMB Stage 2 baseline comparison", "", "| Attacker | Defender | Episodes | Attacker success | Containment | Detection | Mean steps |", "|---|---:|---:|---:|---:|---:|---:|"]
        for summary in self.summaries:
            lines.append(f"| {summary['attacker_policy']} | {summary['defender_policy']} | {summary['episodes']} | {summary['attacker_success_rate']:.3f} | {summary['containment_rate']:.3f} | {summary['detection_rate']:.3f} | {summary['steps']['mean']:.2f} |")
        destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_tournament(config: IMBConfig, matchups: list[Matchup], episodes_per_matchup: int = 25, seed: int = 1000) -> TournamentResult:
    """Run all matchups with independent, deterministic episode seeds."""
    if episodes_per_matchup <= 0:
        raise ValueError("episodes_per_matchup must be positive")
    all_episodes: list[EpisodeMetrics] = []
    summaries: list[dict[str, object]] = []
    for matchup_index, matchup in enumerate(matchups):
        matchup_episodes: list[EpisodeMetrics] = []
        for episode_index in range(episodes_per_matchup):
            episode_seed = seed + matchup_index * episodes_per_matchup + episode_index
            env = IMBEnv(config)
            attacker, defender = matchup.attacker_factory(), matchup.defender_factory()
            attacker.reset(episode_seed + 1)
            defender.reset(episode_seed + 2)
            observations, _ = env.reset(seed=episode_seed)
            attacker_return = defender_return = 0.0
            outcome = "timeout"
            terminated = truncated = False
            while not terminated and not truncated:
                actions = {"attacker": attacker.act(observations["attacker"]), "defender": defender.act(observations["defender"])}
                observations, rewards, terminations, truncations, infos = env.step(actions)
                attacker_return += rewards["attacker"]
                defender_return += rewards["defender"]
                terminated = any(terminations.values())
                truncated = any(truncations.values())
                outcome = infos["attacker"]["outcome"] or outcome
            episode = EpisodeMetrics(episode_seed, matchup.attacker_name, matchup.defender_name, outcome, env.state.step_count, attacker_return, defender_return, env.state.attacker_budget, env.state.defender_budget, env.state.detected, env.state.contained)
            matchup_episodes.append(episode)
            all_episodes.append(episode)
        summaries.append(aggregate_metrics(matchup_episodes))
    return TournamentResult(all_episodes, summaries)
