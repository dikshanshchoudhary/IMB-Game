"""Short independent PPO training loop for the Stage 1 environment."""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from imb.agents import RandomAttacker, RandomDefender, RuleBasedAttacker, RuleBasedDefender
from imb.algorithms import PPOAgent, RolloutBuffer
from imb.environment import IMBEnv

from .config import TrainingConfig


@dataclass(frozen=True, slots=True)
class TrainingResult:
    role: str
    steps: int
    checkpoint: str
    evaluation: dict[str, float]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def opponent_for(name: str):
    opponents = {"random_attacker": RandomAttacker, "random_defender": RandomDefender, "rule_based_attacker": RuleBasedAttacker, "rule_based_defender": RuleBasedDefender}
    if name not in opponents:
        raise ValueError(f"unknown baseline opponent: {name}")
    return opponents[name]


class PPOTrainer:
    """Trains one role while the other role is a fixed baseline opponent."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        seed_everything(config.seed)
        self.env = IMBEnv(config.environment)
        observation_size = int(self.env.observation_space[config.role].shape[0])
        action_count = int(self.env.action_space[config.role].n)
        self.agent = PPOAgent(observation_size, action_count, config.ppo, config.device)
        self.opponent_class = opponent_for(config.opponent)
        self.writer = SummaryWriter(log_dir=config.log_dir)

    def train(self) -> TrainingResult:
        observations, _ = self.env.reset(seed=self.config.seed)
        episode_return = 0.0
        episode_length = 0
        completed_episodes = 0
        update_index = 0
        for global_step in range(0, self.config.total_steps, self.config.rollout_length):
            length = min(self.config.rollout_length, self.config.total_steps - global_step)
            buffer = RolloutBuffer(length, self.agent.observation_size)
            opponent = self.opponent_class()
            opponent.reset(self.config.seed + global_step + 1)
            for _ in range(length):
                action, log_prob, value = self.agent.act(observations[self.config.role])
                opponent_action = opponent.act(observations["defender" if self.config.role == "attacker" else "attacker"])
                actions = {"attacker": action, "defender": opponent_action} if self.config.role == "attacker" else {"attacker": opponent_action, "defender": action}
                next_observations, rewards, terminated, truncated, _ = self.env.step(actions)
                done = any(terminated.values()) or any(truncated.values())
                buffer.add(observations[self.config.role], action, rewards[self.config.role], done, value, log_prob)
                episode_return += rewards[self.config.role]
                episode_length += 1
                observations = next_observations
                if done:
                    completed_episodes += 1
                    self.writer.add_scalar("episode/return", episode_return, global_step + buffer.position)
                    self.writer.add_scalar("episode/length", episode_length, global_step + buffer.position)
                    episode_return = 0.0
                    episode_length = 0
                    observations, _ = self.env.reset(seed=self.config.seed + global_step + buffer.position)
            _, _, last_value = self.agent.act(observations[self.config.role], deterministic=True)
            buffer.finish(last_value, self.config.ppo.gamma, self.config.ppo.gae_lambda)
            metrics = self.agent.update(buffer)
            update_index += 1
            for name, metric in metrics.items():
                self.writer.add_scalar(f"ppo/{name}", metric, update_index)
            self.writer.add_scalar("training/completed_episodes", completed_episodes, global_step + length)
        checkpoint_path = Path(self.config.checkpoint_dir) / f"{self.config.role}_ppo.pt"
        self.agent.save(checkpoint_path)
        evaluation = self.evaluate()
        self.writer.add_scalar("evaluation/mean_return", evaluation["mean_return"], self.config.total_steps)
        self.writer.flush()
        self.writer.close()
        return TrainingResult(self.config.role, self.config.total_steps, str(checkpoint_path), evaluation)

    def evaluate(self) -> dict[str, float]:
        returns: list[float] = []
        successes = containments = 0
        for episode in range(self.config.eval_episodes):
            opponent = self.opponent_class()
            opponent.reset(self.config.seed + 10000 + episode)
            observations, _ = self.env.reset(seed=self.config.seed + 20000 + episode)
            total_return = 0.0
            while True:
                action, _, _ = self.agent.act(observations[self.config.role], deterministic=True)
                opponent_action = opponent.act(observations["defender" if self.config.role == "attacker" else "attacker"])
                actions = {"attacker": action, "defender": opponent_action} if self.config.role == "attacker" else {"attacker": opponent_action, "defender": action}
                observations, rewards, terminated, truncated, infos = self.env.step(actions)
                total_return += rewards[self.config.role]
                if any(terminated.values()) or any(truncated.values()):
                    outcome = infos[self.config.role]["outcome"]
                    successes += outcome == "attacker_success"
                    containments += outcome == "defender_contained"
                    break
            returns.append(total_return)
        return {"mean_return": float(np.mean(returns)), "std_return": float(np.std(returns)), "attacker_success_rate": successes / len(returns), "containment_rate": containments / len(returns)}
