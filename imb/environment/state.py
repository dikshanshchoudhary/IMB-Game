"""State and observation representations."""

from dataclasses import dataclass


@dataclass(slots=True)
class WorldState:
    attacker_node: int
    defender_node: int
    target_node: int
    step_count: int = 0
    attacker_budget: int = 0
    defender_budget: int = 0
    detected: bool = False
    contained: bool = False

