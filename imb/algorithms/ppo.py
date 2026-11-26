"""Small independent PPO implementation for the IMB abstract environment."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


@dataclass(frozen=True, slots=True)
class PPOConfig:
    hidden_size: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    update_epochs: int = 4
    minibatch_size: int = 64
    max_grad_norm: float = 0.5


class PolicyNetwork(nn.Module):
    """Categorical policy over the environment's finite abstract actions."""

    def __init__(self, observation_size: int, action_count: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.model = nn.Sequential(nn.Linear(observation_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, action_count))

    def distribution(self, observations: torch.Tensor) -> Categorical:
        return Categorical(logits=self.model(observations))


class ValueNetwork(nn.Module):
    """State-value estimator for one independently trained role."""

    def __init__(self, observation_size: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.model = nn.Sequential(nn.Linear(observation_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.model(observations).squeeze(-1)


class RolloutBuffer:
    """On-policy transition storage with GAE-Lambda computation."""

    def __init__(self, capacity: int, observation_size: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.observations = np.zeros((capacity, observation_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.values = np.zeros(capacity, dtype=np.float32)
        self.log_probs = np.zeros(capacity, dtype=np.float32)
        self.advantages = np.zeros(capacity, dtype=np.float32)
        self.returns = np.zeros(capacity, dtype=np.float32)
        self.position = 0

    def add(self, observation: np.ndarray, action: int, reward: float, done: bool, value: float, log_prob: float) -> None:
        if self.position >= self.capacity:
            raise IndexError("rollout buffer is full")
        self.observations[self.position] = observation
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.dones[self.position] = float(done)
        self.values[self.position] = value
        self.log_probs[self.position] = log_prob
        self.position += 1

    def finish(self, last_value: float, gamma: float, gae_lambda: float) -> None:
        if self.position == 0:
            raise ValueError("cannot finish an empty rollout")
        gae = 0.0
        next_value = last_value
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
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return {"observations": torch.as_tensor(self.observations, device=device), "actions": torch.as_tensor(self.actions, device=device), "old_log_probs": torch.as_tensor(self.log_probs, device=device), "advantages": advantages, "returns": torch.as_tensor(self.returns, device=device)}


class PPOAgent:
    """Independent actor-critic PPO learner for either IMB role."""

    def __init__(self, observation_size: int, action_count: int, config: PPOConfig | None = None, device: str = "cpu") -> None:
        self.config = config or PPOConfig()
        self.device = torch.device(device)
        self.policy = PolicyNetwork(observation_size, action_count, self.config.hidden_size).to(self.device)
        self.value = ValueNetwork(observation_size, self.config.hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(list(self.policy.parameters()) + list(self.value.parameters()), lr=self.config.learning_rate)
        self.observation_size = observation_size
        self.action_count = action_count

    def act(self, observation: np.ndarray, deterministic: bool = False) -> tuple[int, float, float]:
        with torch.no_grad():
            tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
            distribution = self.policy.distribution(tensor)
            action = torch.argmax(distribution.probs, dim=-1) if deterministic else distribution.sample()
            return int(action.item()), float(distribution.log_prob(action).item()), float(self.value(tensor).item())

    def update(self, buffer: RolloutBuffer) -> dict[str, float]:
        batch = buffer.tensors(self.device)
        size = buffer.capacity
        metrics: dict[str, list[float]] = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": []}
        for _ in range(self.config.update_epochs):
            permutation = torch.randperm(size, device=self.device)
            for start in range(0, size, self.config.minibatch_size):
                indices = permutation[start : start + self.config.minibatch_size]
                distribution = self.policy.distribution(batch["observations"][indices])
                log_probs = distribution.log_prob(batch["actions"][indices])
                ratios = torch.exp(log_probs - batch["old_log_probs"][indices])
                unclipped = ratios * batch["advantages"][indices]
                clipped = torch.clamp(ratios, 1.0 - self.config.clip_epsilon, 1.0 + self.config.clip_epsilon) * batch["advantages"][indices]
                policy_loss = -torch.min(unclipped, clipped).mean()
                values = self.value(batch["observations"][indices])
                value_loss = 0.5 * (batch["returns"][indices] - values).pow(2).mean()
                entropy = distribution.entropy().mean()
                loss = policy_loss + self.config.value_coefficient * value_loss - self.config.entropy_coefficient * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.policy.parameters()) + list(self.value.parameters()), self.config.max_grad_norm)
                self.optimizer.step()
                metrics["policy_loss"].append(float(policy_loss.item()))
                metrics["value_loss"].append(float(value_loss.item()))
                metrics["entropy"].append(float(entropy.item()))
                metrics["approx_kl"].append(float((batch["old_log_probs"][indices] - log_probs).mean().item()))
        return {key: float(np.mean(values)) for key, values in metrics.items()}

    def checkpoint(self) -> dict[str, Any]:
        return {"policy": self.policy.state_dict(), "value": self.value.state_dict(), "optimizer": self.optimizer.state_dict(), "observation_size": self.observation_size, "action_count": self.action_count, "ppo_config": asdict(self.config)}

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint(), destination)

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint["policy"])
        self.value.load_state_dict(checkpoint["value"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
