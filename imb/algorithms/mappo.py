"""Research-oriented MAPPO for the two-agent IMB environment."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .ppo import PolicyNetwork


@dataclass(frozen=True, slots=True)
class MAPPOConfig:
    hidden_size: int = 64
    learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    update_epochs: int = 4
    minibatch_size: int = 64
    max_grad_norm: float = 0.5


class CentralValueNetwork(nn.Module):
    """Centralized critic mapping the joint observation to one value per role."""

    def __init__(self, joint_observation_size: int, agent_count: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.model = nn.Sequential(nn.Linear(joint_observation_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, agent_count))

    def forward(self, joint_observations: torch.Tensor) -> torch.Tensor:
        return self.model(joint_observations)


class MultiAgentRolloutBuffer:
    """Joint on-policy storage with separate rewards and advantages per agent."""

    def __init__(self, capacity: int, observation_size: int, agent_names: tuple[str, ...]) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.agent_names = agent_names
        count = len(agent_names)
        self.observations = np.zeros((capacity, count, observation_size), dtype=np.float32)
        self.actions = np.zeros((capacity, count), dtype=np.int64)
        self.log_probs = np.zeros((capacity, count), dtype=np.float32)
        self.rewards = np.zeros((capacity, count), dtype=np.float32)
        self.values = np.zeros((capacity, count), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.advantages = np.zeros((capacity, count), dtype=np.float32)
        self.returns = np.zeros((capacity, count), dtype=np.float32)
        self.position = 0

    def add(self, observations: dict[str, np.ndarray], actions: dict[str, int], log_probs: dict[str, float], rewards: dict[str, float], value: np.ndarray, done: bool) -> None:
        if self.position >= self.capacity:
            raise IndexError("rollout buffer is full")
        for index, name in enumerate(self.agent_names):
            self.observations[self.position, index] = observations[name]
            self.actions[self.position, index] = actions[name]
            self.log_probs[self.position, index] = log_probs[name]
            self.rewards[self.position, index] = rewards[name]
            self.values[self.position, index] = value[index]
        self.dones[self.position] = float(done)
        self.position += 1

    def finish(self, last_value: np.ndarray, gamma: float, gae_lambda: float) -> None:
        if self.position == 0:
            raise ValueError("cannot finish an empty rollout")
        gae = np.zeros(len(self.agent_names), dtype=np.float32)
        next_value = last_value.astype(np.float32)
        for index in range(self.position - 1, -1, -1):
            nonterminal = 1.0 - self.dones[index]
            delta = self.rewards[index] + gamma * next_value * nonterminal - self.values[index]
            gae = delta + gamma * gae_lambda * nonterminal * gae
            self.advantages[index] = gae
            self.returns[index] = gae + self.values[index]
            next_value = self.values[index]

    def tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        if self.position != self.capacity:
            raise ValueError("rollout buffer must be full before conversion")
        advantages = torch.as_tensor(self.advantages, dtype=torch.float32, device=device)
        advantages = (advantages - advantages.mean(dim=0, keepdim=True)) / (advantages.std(dim=0, unbiased=False, keepdim=True) + 1e-8)
        observations = torch.as_tensor(self.observations, device=device)
        return {"observations": observations, "joint_observations": observations.flatten(start_dim=1), "actions": torch.as_tensor(self.actions, device=device), "old_log_probs": torch.as_tensor(self.log_probs, device=device), "advantages": advantages, "returns": torch.as_tensor(self.returns, device=device)}


class MAPPOAgent:
    """Two decentralized categorical actors trained with one centralized critic."""

    def __init__(self, observation_size: int, action_counts: dict[str, int], config: MAPPOConfig | None = None, device: str = "cpu") -> None:
        self.config = config or MAPPOConfig()
        self.device = torch.device(device)
        self.agent_names = tuple(action_counts)
        self.actors = {name: PolicyNetwork(observation_size, count, self.config.hidden_size).to(self.device) for name, count in action_counts.items()}
        self.critic = CentralValueNetwork(observation_size * len(self.agent_names), len(self.agent_names), self.config.hidden_size).to(self.device)
        actor_parameters = [parameter for actor in self.actors.values() for parameter in actor.parameters()]
        self.actor_optimizer = torch.optim.Adam(actor_parameters, lr=self.config.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_learning_rate)
        self.observation_size = observation_size
        self.action_counts = action_counts

    def act(self, observations: dict[str, np.ndarray], deterministic: bool = False) -> tuple[dict[str, int], dict[str, float], np.ndarray]:
        with torch.no_grad():
            tensors = {name: torch.as_tensor(observations[name], dtype=torch.float32, device=self.device).unsqueeze(0) for name in self.agent_names}
            actions: dict[str, int] = {}
            log_probs: dict[str, float] = {}
            for name in self.agent_names:
                distribution = self.actors[name].distribution(tensors[name])
                action_tensor = torch.argmax(distribution.probs, dim=-1) if deterministic else distribution.sample()
                actions[name] = int(action_tensor.item())
                log_probs[name] = float(distribution.log_prob(action_tensor).item())
            joint = torch.cat([tensors[name] for name in self.agent_names], dim=-1)
            values = self.critic(joint).squeeze(0).cpu().numpy()
            return actions, log_probs, values

    def update(self, buffer: MultiAgentRolloutBuffer) -> dict[str, float]:
        batch = buffer.tensors(self.device)
        size = buffer.capacity
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        for _ in range(self.config.update_epochs):
            permutation = torch.randperm(size, device=self.device)
            for start in range(0, size, self.config.minibatch_size):
                indices = permutation[start : start + self.config.minibatch_size]
                actor_loss = torch.zeros((), device=self.device)
                entropy = torch.zeros((), device=self.device)
                for agent_index, name in enumerate(self.agent_names):
                    distribution = self.actors[name].distribution(batch["observations"][indices, agent_index])
                    log_probs = distribution.log_prob(batch["actions"][indices, agent_index])
                    ratios = torch.exp(log_probs - batch["old_log_probs"][indices, agent_index])
                    advantage = batch["advantages"][indices, agent_index]
                    surrogate = torch.min(ratios * advantage, torch.clamp(ratios, 1.0 - self.config.clip_epsilon, 1.0 + self.config.clip_epsilon) * advantage)
                    actor_loss = actor_loss - surrogate.mean()
                    entropy = entropy + distribution.entropy().mean()
                actor_loss = actor_loss / len(self.agent_names) - self.config.entropy_coefficient * entropy / len(self.agent_names)
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_([parameter for actor in self.actors.values() for parameter in actor.parameters()], self.config.max_grad_norm)
                self.actor_optimizer.step()
                values = self.critic(batch["joint_observations"][indices])
                value_loss = 0.5 * (batch["returns"][indices] - values).pow(2).mean()
                self.critic_optimizer.zero_grad(set_to_none=True)
                (self.config.value_coefficient * value_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
                self.critic_optimizer.step()
                policy_losses.append(float(actor_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float((entropy / len(self.agent_names)).item()))
        return {"policy_loss": float(np.mean(policy_losses)), "value_loss": float(np.mean(value_losses)), "entropy": float(np.mean(entropies))}

    def checkpoint(self) -> dict[str, Any]:
        return {"actors": {name: actor.state_dict() for name, actor in self.actors.items()}, "critic": self.critic.state_dict(), "actor_optimizer": self.actor_optimizer.state_dict(), "critic_optimizer": self.critic_optimizer.state_dict(), "observation_size": self.observation_size, "action_counts": self.action_counts, "mappo_config": asdict(self.config)}

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint(), destination)

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        for name, actor in self.actors.items():
            actor.load_state_dict(checkpoint["actors"][name])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
