"""Interactive simulation controls backed by the existing IMB environment."""

from dataclasses import dataclass
from pathlib import Path

from imb.agents import RandomAttacker, RandomDefender, RuleBasedAttacker, RuleBasedDefender
from imb.environment import IMBConfig, IMBEnv
from imb.experiments.stage5 import make_mappo_factory, make_ppo_factory


@dataclass(frozen=True, slots=True)
class SimulationResult:
    env: IMBEnv
    outcome: str
    attacker_return: float
    defender_return: float
    steps: int


def policy_factory(selection: str, role: str, checkpoint: str | None = None):
    if selection == "Random":
        return RandomAttacker if role == "attacker" else RandomDefender
    if selection == "Rule-based":
        return RuleBasedAttacker if role == "attacker" else RuleBasedDefender
    if selection == "PPO checkpoint":
        if not checkpoint:
            raise ValueError(f"select a PPO checkpoint for {role}")
        return make_ppo_factory(checkpoint, role)
    if selection == "MAPPO checkpoint":
        if not checkpoint:
            raise ValueError(f"select a MAPPO checkpoint for {role}")
        return make_mappo_factory(checkpoint, role)
    raise ValueError(f"unknown policy selection: {selection}")


def run_simulation(config: IMBConfig, attacker_selection: str, defender_selection: str, seed: int, attacker_checkpoint: str | None = None, defender_checkpoint: str | None = None) -> SimulationResult:
    env = IMBEnv(config)
    attacker = policy_factory(attacker_selection, "attacker", attacker_checkpoint)()
    defender = policy_factory(defender_selection, "defender", defender_checkpoint)()
    observations, _ = env.reset(seed=seed)
    attacker.reset(seed + 1)
    defender.reset(seed + 2)
    attacker_return = defender_return = 0.0
    outcome = "timeout"
    while True:
        observations, rewards, terminated, truncated, infos = env.step({"attacker": attacker.act(observations["attacker"]), "defender": defender.act(observations["defender"])})
        attacker_return += rewards["attacker"]
        defender_return += rewards["defender"]
        if any(terminated.values()) or any(truncated.values()):
            outcome = infos["attacker"]["outcome"] or outcome
            break
    return SimulationResult(env, outcome, attacker_return, defender_return, env.state.step_count)
