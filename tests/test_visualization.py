from imb.environment import IMBConfig, IMBEnv
from visualization.metrics import numeric
from visualization.network_view import topology_figure
from visualization.simulation_view import run_simulation


def test_topology_figure_uses_reset_environment():
    env = IMBEnv(IMBConfig(num_nodes=6))
    env.reset(seed=2)
    figure = topology_figure(env)
    assert len(figure.data) == 2


def test_simulation_view_reuses_abstract_environment():
    result = run_simulation(IMBConfig(num_nodes=6, max_steps=8), "Random", "Rule-based", seed=3)
    assert result.steps <= 8
    assert result.outcome in {"attacker_success", "defender_contained", "timeout"}


def test_numeric_parser():
    assert numeric("1.25") == 1.25
    assert numeric("not-a-number", 0.0) == 0.0
