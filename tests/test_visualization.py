from imb.environment import IMBConfig, IMBEnv
from imb.algorithms import PPOAgent, PPOConfig
from visualization.metrics import numeric
from visualization.model_manager import inspect_checkpoint
from visualization.network_view import topology_figure
from visualization.simulation_view import run_simulation, state_figure, trace_figure


def test_topology_figure_uses_reset_environment():
    env = IMBEnv(IMBConfig(num_nodes=6))
    env.reset(seed=2)
    figure = topology_figure(env)
    assert len(figure.data) == 2


def test_simulation_view_reuses_abstract_environment():
    result = run_simulation(IMBConfig(num_nodes=6, max_steps=8), "Random", "Rule-based", seed=3)
    assert result.steps <= 8
    assert result.outcome in {"attacker_success", "defender_contained", "timeout"}
    assert len(result.trace) == result.steps
    assert len(trace_figure(result).data) == 2
    assert len(state_figure(result).data) == 4


def test_numeric_parser():
    assert numeric("1.25") == 1.25
    assert numeric("not-a-number", 0.0) == 0.0


def test_model_manager_reads_checkpoint_metadata(tmp_path):
    checkpoint = tmp_path / "agent.pt"
    PPOAgent(4, 3, PPOConfig(hidden_size=8)).save(checkpoint)
    info = inspect_checkpoint(checkpoint)
    assert info.kind == "PPO"
    assert info.observation_size == 4
    assert info.action_count == 3
