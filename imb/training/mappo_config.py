"""Configuration for centralized-training/decentralized-execution MAPPO."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from imb.algorithms import MAPPOConfig
from imb.environment import IMBConfig


@dataclass(frozen=True, slots=True)
class MAPPOTrainingConfig:
    total_steps: int = 512
    rollout_length: int = 128
    seed: int = 789
    device: str = "cpu"
    checkpoint_dir: str = "checkpoints/stage4"
    log_dir: str = "logs/stage4/mappo"
    eval_episodes: int = 5
    baseline_attacker: str = "rule_based_attacker"
    baseline_defender: str = "rule_based_defender"
    ppo_attacker_checkpoint: str | None = None
    ppo_defender_checkpoint: str | None = None
    environment: IMBConfig = IMBConfig()
    mappo: MAPPOConfig = MAPPOConfig()

    def __post_init__(self) -> None:
        if self.total_steps <= 0 or self.rollout_length <= 0 or self.eval_episodes <= 0:
            raise ValueError("training lengths must be positive")


def load_mappo_config(path: str | Path) -> MAPPOTrainingConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    environment = IMBConfig(**raw.pop("environment", {}))
    mappo = MAPPOConfig(**raw.pop("mappo", {}))
    return MAPPOTrainingConfig(environment=environment, mappo=mappo, **raw)
