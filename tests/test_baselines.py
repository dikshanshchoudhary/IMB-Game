import numpy as np

from imb.agents import RandomAttacker, RandomDefender, RuleBasedAttacker, RuleBasedDefender
from imb.environment import IMBConfig, IMBEnv


def test_baselines_return_valid_actions_from_observations():
    env = IMBEnv(IMBConfig(num_nodes=6))
    observations, _ = env.reset(seed=5)
    policies = [(RandomAttacker(), "attacker"), (RuleBasedAttacker(), "attacker"), (RandomDefender(), "defender"), (RuleBasedDefender(), "defender")]
    for policy, role in policies:
        policy.reset(9)
        assert env.action_space[role].contains(policy.act(observations[role]))


def test_random_policy_reproducibility():
    observation = np.zeros(10, dtype=np.float32)
    first, second = RandomAttacker(), RandomAttacker()
    first.reset(42)
    second.reset(42)
    assert [first.act(observation) for _ in range(8)] == [second.act(observation) for _ in range(8)]


def test_rule_defender_contains_after_detection_signal():
    observation = np.zeros(10, dtype=np.float32)
    observation[-5:] = [1.0, 0.2, 1.0, 0.0, 1.0]
    assert RuleBasedDefender().act(observation) == 2
