import numpy as np
import pytest

from imb.agents import RandomAttacker, RandomDefender, RuleBasedAttacker, RuleBasedDefender
from imb.environment import IMBConfig
from imb.experiments.stage5 import OpponentPool, builtin_matchups, default_scenarios, run_robustness_experiment


def test_scenarios_vary_conditions_but_keep_observation_width():
    scenarios = default_scenarios(IMBConfig(num_nodes=8), seed=3)
    assert {scenario.config.edge_probability for scenario in scenarios} >= {0.12, 0.55}
    assert len({scenario.config.observation_radius for scenario in scenarios}) > 1
    assert len({scenario.config.num_nodes for scenario in scenarios}) == 1


def test_opponent_pool_is_reproducible():
    pool = OpponentPool([RandomDefender, RuleBasedDefender], seed=10)
    first = [pool.sample(index).name for index in range(10)]
    second = [pool.sample(index).name for index in range(10)]
    assert first == second


def test_stage5_experiment_is_reproducible(tmp_path):
    scenarios = default_scenarios(IMBConfig(num_nodes=6, max_steps=8), seed=2)[:2]
    first = run_robustness_experiment(scenarios, builtin_matchups()[:1], episodes_per_scenario=2, seeds=[4, 5])
    second = run_robustness_experiment(scenarios, builtin_matchups()[:1], episodes_per_scenario=2, seeds=[4, 5])
    assert first.rows == second.rows
    first.write(tmp_path / "results")
    assert (tmp_path / "results" / "summaries.json").exists()


def test_empty_pool_and_invalid_episode_count_fail():
    with pytest.raises(ValueError):
        OpponentPool([])
    with pytest.raises(ValueError):
        run_robustness_experiment(default_scenarios(IMBConfig())[:1], builtin_matchups()[:1], episodes_per_scenario=0)
