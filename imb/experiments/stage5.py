"""Reproducible self-play, opponent-pool, and robustness evaluation framework."""

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
import torch

from imb.agents import RandomAttacker, RandomDefender, RuleBasedAttacker, RuleBasedDefender
from imb.algorithms import MAPPOAgent, MAPPOConfig, PPOAgent, PPOConfig
from imb.environment import IMBConfig, IMBEnv


class ActionPolicy(Protocol):
    name: str

    def reset(self, seed: int | None = None) -> None: ...
    def act(self, observation: np.ndarray) -> int: ...


PolicyFactory = Callable[[], ActionPolicy]


@dataclass(frozen=True, slots=True)
class Scenario:
    """One fixed-width environment condition used for robustness evaluation."""

    name: str
    config: IMBConfig
    split: str = "evaluation"


@dataclass(frozen=True, slots=True)
class ExperimentRow:
    seed: int
    scenario: str
    split: str
    attacker_policy: str
    defender_policy: str
    outcome: str
    steps: int
    attacker_return: float
    defender_return: float
    detected: bool
    contained: bool


@dataclass(frozen=True, slots=True)
class ExperimentResult:
    rows: list[ExperimentRow]

    def summaries(self) -> list[dict[str, object]]:
        groups: dict[tuple[str, str, str], list[ExperimentRow]] = {}
        for row in self.rows:
            groups.setdefault((row.scenario, row.attacker_policy, row.defender_policy), []).append(row)
        output: list[dict[str, object]] = []
        for (scenario, attacker, defender), rows in groups.items():
            output.append({"scenario": scenario, "attacker_policy": attacker, "defender_policy": defender, "episodes": len(rows), "attacker_success_rate": sum(r.outcome == "attacker_success" for r in rows) / len(rows), "containment_rate": sum(r.contained for r in rows) / len(rows), "detection_rate": sum(r.detected for r in rows) / len(rows), "mean_attacker_return": float(np.mean([r.attacker_return for r in rows])), "mean_defender_return": float(np.mean([r.defender_return for r in rows])), "mean_steps": float(np.mean([r.steps for r in rows]))})
        return output

    def write(self, output_dir: str | Path) -> None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        rows = [asdict(row) for row in self.rows]
        (destination / "episodes.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        (destination / "summaries.json").write_text(json.dumps(self.summaries(), indent=2), encoding="utf-8")
        with (destination / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


class OpponentPool:
    """Deterministically samples diverse opponents for self-play/evaluation."""

    def __init__(self, factories: list[PolicyFactory], seed: int = 0) -> None:
        if not factories:
            raise ValueError("opponent pool cannot be empty")
        self.factories = factories
        self.seed = seed

    def sample(self, episode_seed: int) -> ActionPolicy:
        rng = np.random.default_rng(self.seed + episode_seed)
        policy = self.factories[int(rng.integers(len(self.factories)))]()
        policy.reset(self.seed + episode_seed + 1)
        return policy


def default_scenarios(base: IMBConfig, seed: int = 0) -> list[Scenario]:
    """Create fixed-width train/validation/generalization conditions."""
    return [
        Scenario("nominal", base, "validation"),
        Scenario("sparse_topology", IMBConfig(num_nodes=base.num_nodes, edge_probability=0.12, max_steps=base.max_steps, initial_budget=base.initial_budget, monitoring_budget=base.monitoring_budget, alert_probability=base.alert_probability, observation_radius=base.observation_radius, seed=seed), "generalization"),
        Scenario("dense_topology", IMBConfig(num_nodes=base.num_nodes, edge_probability=0.55, max_steps=base.max_steps, initial_budget=base.initial_budget, monitoring_budget=base.monitoring_budget, alert_probability=base.alert_probability, observation_radius=base.observation_radius, seed=seed), "generalization"),
        Scenario("scarce_resources", IMBConfig(num_nodes=base.num_nodes, edge_probability=base.edge_probability, max_steps=base.max_steps, initial_budget=max(1, base.initial_budget // 2), monitoring_budget=1, alert_probability=base.alert_probability, observation_radius=base.observation_radius, seed=seed), "generalization"),
        Scenario("limited_observation", IMBConfig(num_nodes=base.num_nodes, edge_probability=base.edge_probability, max_steps=base.max_steps, initial_budget=base.initial_budget, monitoring_budget=base.monitoring_budget, alert_probability=base.alert_probability, observation_radius=0, seed=seed), "generalization"),
        Scenario("wide_observation", IMBConfig(num_nodes=base.num_nodes, edge_probability=base.edge_probability, max_steps=base.max_steps, initial_budget=base.initial_budget, monitoring_budget=base.monitoring_budget, alert_probability=base.alert_probability, observation_radius=2, seed=seed), "generalization"),
    ]


def _episode(attacker: ActionPolicy, defender: ActionPolicy, scenario: Scenario, seed: int) -> ExperimentRow:
    env = IMBEnv(scenario.config)
    attacker.reset(seed + 1)
    defender.reset(seed + 2)
    observations, _ = env.reset(seed=seed)
    attacker_return = defender_return = 0.0
    while True:
        observations, rewards, terminated, truncated, infos = env.step({"attacker": attacker.act(observations["attacker"]), "defender": defender.act(observations["defender"])})
        attacker_return += rewards["attacker"]
        defender_return += rewards["defender"]
        if any(terminated.values()) or any(truncated.values()):
            outcome = infos["attacker"]["outcome"] or "timeout"
            return ExperimentRow(seed, scenario.name, scenario.split, attacker.name, defender.name, outcome, env.state.step_count, attacker_return, defender_return, env.state.detected, env.state.contained)


def run_robustness_experiment(scenarios: list[Scenario], matchups: list[tuple[str, PolicyFactory, str, PolicyFactory]], episodes_per_scenario: int = 5, seeds: list[int] | None = None) -> ExperimentResult:
    """Evaluate fixed policies over scenario and seed axes."""
    if episodes_per_scenario <= 0:
        raise ValueError("episodes_per_scenario must be positive")
    seeds = seeds or [1000 + index for index in range(episodes_per_scenario)]
    rows: list[ExperimentRow] = []
    for scenario_index, scenario in enumerate(scenarios):
        for matchup_index, (_, attacker_factory, _, defender_factory) in enumerate(matchups):
            for episode_index in range(episodes_per_scenario):
                seed = seeds[episode_index] + scenario_index * 10000 + matchup_index * 1000
                rows.append(_episode(attacker_factory(), defender_factory(), scenario, seed))
    return ExperimentResult(rows)


def run_pool_episode(scenario: Scenario, attacker: ActionPolicy, defender_pool: OpponentPool, seed: int) -> ExperimentRow:
    """Run one current-policy-vs-sampled-opponent episode for adaptation studies."""
    return _episode(attacker, defender_pool.sample(seed), scenario, seed)


def make_ppo_factory(checkpoint: str | Path, role: str, device: str = "cpu") -> PolicyFactory:
    """Create a local-observation policy factory from a Stage 3 checkpoint."""
    checkpoint_data = torch.load(checkpoint, map_location=device, weights_only=False)
    config = PPOConfig(**checkpoint_data.get("ppo_config", {}))
    agent = PPOAgent(int(checkpoint_data["observation_size"]), int(checkpoint_data["action_count"]), config, device)
    agent.load(checkpoint)

    class LoadedPPO:
        name = f"ppo_{role}"

        def reset(self, seed: int | None = None) -> None:
            torch.manual_seed(seed or 0)

        def act(self, observation: np.ndarray) -> int:
            return agent.act(observation, deterministic=True)[0]

    return LoadedPPO


def make_mappo_factory(checkpoint: str | Path, role: str, device: str = "cpu") -> PolicyFactory:
    """Create a decentralized actor factory from a Stage 4 MAPPO checkpoint."""
    checkpoint_data = torch.load(checkpoint, map_location=device, weights_only=False)
    config = MAPPOConfig(**checkpoint_data.get("mappo_config", {}))
    agent = MAPPOAgent(int(checkpoint_data["observation_size"]), checkpoint_data["action_counts"], config, device)
    agent.load(checkpoint)

    class LoadedMAPPO:
        name = f"mappo_{role}"

        def reset(self, seed: int | None = None) -> None:
            torch.manual_seed(seed or 0)

        def act(self, observation: np.ndarray) -> int:
            with torch.no_grad():
                tensor = torch.as_tensor(observation, dtype=torch.float32, device=agent.device).unsqueeze(0)
                distribution = agent.actors[role].distribution(tensor)
                return int(torch.argmax(distribution.probs, dim=-1).item())

    return LoadedMAPPO


def builtin_matchups() -> list[tuple[str, PolicyFactory, str, PolicyFactory]]:
    return [("random_rule", RandomAttacker, "rule_based_defender", RuleBasedDefender), ("rule_random", RuleBasedAttacker, "random_defender", RandomDefender), ("rule_rule", RuleBasedAttacker, "rule_based_defender", RuleBasedDefender)]
