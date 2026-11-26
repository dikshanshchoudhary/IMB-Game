"""Random and deterministic rule-based baseline agents."""

import numpy as np

from .base import feature_slice


class _SeededPolicy:
    def __init__(self, name: str, action_count: int = 3) -> None:
        self.name = name
        self.action_count = action_count
        self._rng = np.random.default_rng()

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)


class RandomAttacker(_SeededPolicy):
    """Uniform random attacker over the abstract attacker action space."""

    def __init__(self) -> None:
        super().__init__("random_attacker")

    def act(self, observation: np.ndarray) -> int:
        feature_slice(observation)
        return int(self._rng.integers(self.action_count))


class RandomDefender(_SeededPolicy):
    """Uniform random defender over the abstract defender action space."""

    def __init__(self) -> None:
        super().__init__("random_defender")

    def act(self, observation: np.ndarray) -> int:
        feature_slice(observation)
        return int(self._rng.integers(self.action_count))


class RuleBasedAttacker(_SeededPolicy):
    """Progress-oriented attacker using only its observation features."""

    def __init__(self) -> None:
        super().__init__("rule_based_attacker")

    def act(self, observation: np.ndarray) -> int:
        features = feature_slice(observation)
        if features["budget"] <= 0.0:
            return 0
        return 2 if features["progress"] < 0.95 else 0


class RuleBasedDefender(_SeededPolicy):
    """Monitor until an alert exists, then contain on the next action."""

    def __init__(self) -> None:
        super().__init__("rule_based_defender")

    def act(self, observation: np.ndarray) -> int:
        features = feature_slice(observation)
        if features["contained"] > 0.0 or features["budget"] <= 0.0:
            return 0
        if features["detected"] > 0.0:
            return 2
        return 1
