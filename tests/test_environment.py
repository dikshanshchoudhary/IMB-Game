import numpy as np
import pytest

from imb.environment import IMBConfig, IMBEnv


def test_reset_is_reproducible():
    first = IMBEnv(IMBConfig(seed=11))
    second = IMBEnv(IMBConfig(seed=11))
    obs_a, info_a = first.reset(seed=11)
    obs_b, info_b = second.reset(seed=11)
    assert info_a["target_node"] == info_b["target_node"]
    assert np.array_equal(obs_a["attacker"], obs_b["attacker"])


def test_spaces_and_step_contract():
    env = IMBEnv(IMBConfig(num_nodes=6, max_steps=4))
    observations, _ = env.reset(seed=2)
    assert env.observation_space["attacker"].contains(observations["attacker"])
    result = env.step({"attacker": 0, "defender": 0})
    assert len(result) == 5
    assert set(result[1]) == {"attacker", "defender"}


def test_invalid_actions_fail_loudly():
    env = IMBEnv()
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.step({"attacker": 99, "defender": 0})


def test_budget_never_becomes_negative():
    env = IMBEnv(IMBConfig(num_nodes=6, initial_budget=1, monitoring_budget=1))
    env.reset(seed=3)
    for _ in range(10):
        _, _, terminated, truncated, _ = env.step({"attacker": 1, "defender": 1})
        assert env.state.attacker_budget >= 0
        assert env.state.defender_budget >= 0
        if any(terminated.values()) or any(truncated.values()):
            break


def test_config_validation():
    with pytest.raises(ValueError):
        IMBConfig(num_nodes=2)
