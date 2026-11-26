"""Interactive simulation controls backed by the existing IMB environment."""

from dataclasses import dataclass

import plotly.graph_objects as go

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
    trace: list[dict[str, float | int | bool | str]]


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
    trace: list[dict[str, float | int | bool | str]] = []
    while True:
        attacker_action = attacker.act(observations["attacker"])
        defender_action = defender.act(observations["defender"])
        observations, rewards, terminated, truncated, infos = env.step({"attacker": attacker_action, "defender": defender_action})
        attacker_return += rewards["attacker"]
        defender_return += rewards["defender"]
        trace.append({"step": env.state.step_count, "attacker_action": attacker_action, "defender_action": defender_action, "attacker_reward": rewards["attacker"], "defender_reward": rewards["defender"], "attacker_node": env.state.attacker_node, "defender_node": env.state.defender_node, "detected": env.state.detected, "contained": env.state.contained})
        if any(terminated.values()) or any(truncated.values()):
            outcome = infos["attacker"]["outcome"] or outcome
            break
    return SimulationResult(env, outcome, attacker_return, defender_return, env.state.step_count, trace)


def trace_figure(result: SimulationResult) -> go.Figure:
    """Plot per-step rewards and abstract state flags for the dashboard."""
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=[row["step"] for row in result.trace], y=[row["attacker_reward"] for row in result.trace], mode="lines+markers", name="attacker reward", line={"color": "#d1495b"}))
    figure.add_trace(go.Scatter(x=[row["step"] for row in result.trace], y=[row["defender_reward"] for row in result.trace], mode="lines+markers", name="defender reward", line={"color": "#247ba0"}))
    figure.update_layout(title="Episode reward trace", xaxis_title="Step", yaxis_title="Reward", template="plotly_white", margin={"l": 20, "r": 20, "t": 45, "b": 20}, legend={"orientation": "h"})
    return figure


def state_figure(result: SimulationResult) -> go.Figure:
    """Plot abstract positions and detection state over the episode."""
    steps = [row["step"] for row in result.trace]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=steps, y=[row["attacker_node"] for row in result.trace], mode="lines+markers", name="attacker node", line={"color": "#d1495b", "width": 3}))
    figure.add_trace(go.Scatter(x=steps, y=[row["defender_node"] for row in result.trace], mode="lines+markers", name="defender node", line={"color": "#247ba0", "width": 3}))
    figure.add_trace(go.Scatter(x=steps, y=[int(row["detected"]) for row in result.trace], mode="lines", name="detected", line={"color": "#f0a202", "dash": "dot"}, yaxis="y2"))
    figure.add_trace(go.Scatter(x=steps, y=[int(row["contained"]) for row in result.trace], mode="lines", name="contained", line={"color": "#2a9d8f", "dash": "dash"}, yaxis="y2"))
    figure.update_layout(title="Abstract state timeline", template="plotly_white", xaxis_title="Step", yaxis_title="Node id", yaxis2={"title": "Flag", "overlaying": "y", "side": "right", "range": [-0.05, 1.05]}, margin={"l": 20, "r": 20, "t": 45, "b": 20}, legend={"orientation": "h"})
    return figure
