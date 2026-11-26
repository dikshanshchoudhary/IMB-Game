"""Interfaces shared by all non-learning baseline policies."""

from collections.abc import Mapping
from typing import Protocol

import numpy as np


class Policy(Protocol):
    """Minimal observation-only policy contract."""

    name: str

    def reset(self, seed: int | None = None) -> None:
        """Reset episode-local state."""

    def act(self, observation: np.ndarray) -> int:
        """Return one action from the role's action space."""


def feature_slice(observation: np.ndarray) -> Mapping[str, float]:
    """Decode the five common features appended by the Stage 1 environment."""
    if observation.ndim != 1 or observation.size < 5:
        raise ValueError("expected a one-dimensional Stage 1 observation")
    budget, progress, detected, contained, _ = observation[-5:]
    return {"budget": float(budget), "progress": float(progress), "detected": float(detected), "contained": float(contained)}
