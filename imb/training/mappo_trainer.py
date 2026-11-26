"""MAPPO collection, optimization, checkpointing, and comparison evaluation."""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from imb.agents import RandomAttacker, RandomDefender, RuleBasedAttacker, RuleBasedDefender
from imb.algorithms import MAPPOAgent, MultiAgentRolloutBuffer, PPOAgent, PPOConfig
from imb.environment import IMBEnv

from .mappo_config import MAPPOTrainingConfig


@dataclass(frozen=True, slots=True)
class MAPPOTrainingResult:
    steps: int
    checkpoint: str
    evaluation: dict[str, float]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def baseline_class(name: str):
    policies = {"random_attacker": RandomAttacker, "random_defender": RandomDefender, "rule_based_attacker": RuleBasedAttacker, "rule_based_defender": RuleBasedDefender}
    if name not in policies:
        raise ValueError(f"unknown baseline policy: {name}")
    return policies[name]


class MAPPOTrainer:
    """Trains both roles jointly; execution uses only each actor's local observation."""

    def __init__(self, config: MAPPOTrainingConfig) -> None:
        self.config = config
        seed_everything(config.seed)
        self.env = IMBEnv(config.environment)
        names = tuple(self.env.possible_agents)
        observation_size = int(self.env.observation_space[names[0]].shape[0])
        action_counts = {name: int(self.env.action_space[name].n) for name in names}
        self.agent = MAPPOAgent(observation_size, action_counts, config.mappo, config.device)
        self.writer = SummaryWriter(log_dir=config.log_dir)

    def train(self) -> MAPPOTrainingResult:
        observations, _ = self.env.reset(seed=self.config.seed)
        update_index = 0
        for global_step in range(0, self.config.total_steps, self.config.rollout_length):
            length = min(self.config.rollout_length, self.config.total_steps - global_step)
            buffer = MultiAgentRolloutBuffer(length, self.agent.observation_size, self.agent.agent_names)
            for _ in range(length):
                actions, log_probs, values = self.agent.act(observations)
                next_observations, rewards, terminated, truncated, _ = self.env.step(actions)
                done = any(terminated.values()) or any(truncated.values())
                buffer.add(observations, actions, log_probs, rewards, values, done)
                observations = next_observations
                if done:
                    observations, _ = self.env.reset(seed=self.config.seed + global_step + buffer.position)
            _, _, last_values = self.agent.act(observations, deterministic=True)
            buffer.finish(last_values, self.config.mappo.gamma, self.config.mappo.gae_lambda)
            metrics = self.agent.update(buffer)
            update_index += 1
            for name, metric in metrics.items():
                self.writer.add_scalar(f"mappo/{name}", metric, update_index)
        checkpoint = Path(self.config.checkpoint_dir) / "mappo.pt"
        self.agent.save(checkpoint)
        evaluation = self.evaluate()
        for name, metric in evaluation.items():
            self.writer.add_scalar(f"evaluation/{name}", metric, self.config.total_steps)
        self.writer.flush()
        self.writer.close()
        return MAPPOTrainingResult(self.config.total_steps, str(checkpoint), evaluation)

    def evaluate(self) -> dict[str, float]:
        """Compare the trained pair against baselines and available PPO checkpoints."""
        results: dict[str, list[float]] = {"mappo_pair_return": [], "baseline_pair_return": [], "mappo_vs_ppo_return": []}
        successes = containments = 0
        for episode in range(self.config.eval_episodes):
            observations, _ = self.env.reset(seed=self.config.seed + 10000 + episode)
            baseline_attacker = baseline_class(self.config.baseline_attacker)()
            baseline_defender = baseline_class(self.config.baseline_defender)()
            baseline_attacker.reset(self.config.seed + episode)
            baseline_defender.reset(self.config.seed + 100 + episode)
            mappo_returns = {name: 0.0 for name in self.agent.agent_names}
            baseline_return = 0.0
            while True:
                mappo_actions, _, _ = self.agent.act(observations, deterministic=True)
                observations, rewards, terminated, truncated, infos = self.env.step(mappo_actions)
                mappo_returns["attacker"] += rewards["attacker"]
                mappo_returns["defender"] += rewards["defender"]
                if any(terminated.values()) or any(truncated.values()):
                    outcome = infos["attacker"]["outcome"]
                    successes += outcome == "attacker_success"
                    containments += outcome == "defender_contained"
                    break
            results["mappo_pair_return"].append(float(mappo_returns["attacker"] - mappo_returns["defender"]))
            observations, _ = self.env.reset(seed=self.config.seed + 20000 + episode)
            while True:
                actions = {"attacker": baseline_attacker.act(observations["attacker"]), "defender": baseline_defender.act(observations["defender"])}
                observations, rewards, terminated, truncated, _ = self.env.step(actions)
                baseline_return += rewards["attacker"] - rewards["defender"]
                if any(terminated.values()) or any(truncated.values()):
                    break
            results["baseline_pair_return"].append(float(baseline_return))
            if self.config.ppo_attacker_checkpoint and self.config.ppo_defender_checkpoint:
                ppo_attacker = self._load_ppo(self.config.ppo_attacker_checkpoint)
                ppo_defender = self._load_ppo(self.config.ppo_defender_checkpoint)
                observations, _ = self.env.reset(seed=self.config.seed + 30000 + episode)
                mixed_return = 0.0
                while True:
                    attacker_action, _, _ = ppo_attacker.act(observations["attacker"], deterministic=True)
                    defender_action, _, _ = ppo_defender.act(observations["defender"], deterministic=True)
                    observations, rewards, terminated, truncated, _ = self.env.step({"attacker": attacker_action, "defender": defender_action})
                    mixed_return += rewards["attacker"] - rewards["defender"]
                    if any(terminated.values()) or any(truncated.values()):
                        break
                results["mappo_vs_ppo_return"].append(float(mixed_return))
        return {f"{name}_mean": float(np.mean(values)) for name, values in results.items() if values} | {"mappo_success_rate": successes / self.config.eval_episodes, "mappo_containment_rate": containments / self.config.eval_episodes}

    def _load_ppo(self, checkpoint_path: str | None) -> PPOAgent:
        if checkpoint_path is None:
            raise ValueError("a PPO checkpoint is required for comparison")
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device, weights_only=False)
        ppo_config = PPOConfig(**checkpoint.get("ppo_config", {}))
        agent = PPOAgent(int(checkpoint["observation_size"]), int(checkpoint["action_count"]), ppo_config, self.config.device)
        agent.load(checkpoint_path)
        return agent
