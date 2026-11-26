"""Reward shaping kept separate so research variants can replace it."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RewardConfig:
    attacker_progress: float = 0.15
    attacker_success: float = 10.0
    attacker_detection: float = -0.4
    attacker_contained: float = -8.0
    defender_detection: float = 0.5
    defender_containment: float = 8.0
    defender_cost: float = -0.1


def terminal_rewards(outcome: str, config: RewardConfig) -> tuple[float, float]:
    if outcome == "attacker_success":
        return config.attacker_success, -config.defender_containment
    if outcome == "defender_contained":
        return config.attacker_contained, config.defender_containment
    return 0.0, 0.0
