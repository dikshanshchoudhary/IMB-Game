"""Validated configuration for the abstract environment."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class IMBConfig:
    """Environment parameters kept explicit for reproducible experiments."""

    num_nodes: int = 12
    edge_probability: float = 0.22
    max_steps: int = 80
    initial_budget: int = 8
    monitoring_budget: int = 3
    alert_probability: float = 0.35
    observation_radius: int = 1
    seed: int | None = 7

    def __post_init__(self) -> None:
        if self.num_nodes < 3:
            raise ValueError("num_nodes must be at least 3")
        if not 0.0 <= self.edge_probability <= 1.0:
            raise ValueError("edge_probability must be in [0, 1]")
        if self.max_steps <= 0 or self.initial_budget < 0 or self.monitoring_budget < 0:
            raise ValueError("step and budget values must be non-negative, max_steps positive")
        if not 0.0 <= self.alert_probability <= 1.0:
            raise ValueError("alert_probability must be in [0, 1]")
        if self.observation_radius < 0:
            raise ValueError("observation_radius must be non-negative")
