"""YAML-backed short-run PPO configuration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from imb.algorithms import PPOConfig
from imb.environment import IMBConfig


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    role: str = "attacker"
    opponent: str = "rule_based_defender"
    total_steps: int = 512
    rollout_length: int = 128
    seed: int = 123
    device: str = "cpu"
    checkpoint_dir: str = "checkpoints/stage3"
    log_dir: str = "logs/stage3"
    eval_episodes: int = 5
    environment: IMBConfig = IMBConfig()
    ppo: PPOConfig = PPOConfig()

    def __post_init__(self) -> None:
        if self.role not in {"attacker", "defender"}:
            raise ValueError("role must be attacker or defender")
        if self.total_steps <= 0 or self.rollout_length <= 0 or self.eval_episodes <= 0:
            raise ValueError("training lengths must be positive")


def load_training_config(path: str | Path) -> TrainingConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    environment = IMBConfig(**raw.pop("environment", {}))
    ppo = PPOConfig(**raw.pop("ppo", {}))
    return TrainingConfig(environment=environment, ppo=ppo, **raw)
