import numpy as np
import torch

from imb.algorithms import PPOAgent, PPOConfig, RolloutBuffer


def test_gae_returns_and_advantages_are_finite():
    buffer = RolloutBuffer(3, 2)
    for index in range(3):
        buffer.add(np.ones(2, dtype=np.float32) * index, 0, 1.0, index == 2, 0.5, -0.2)
    buffer.finish(0.0, gamma=0.99, gae_lambda=0.95)
    assert np.isfinite(buffer.advantages).all()
    assert np.isfinite(buffer.returns).all()
    assert buffer.returns[-1] == 1.0


def test_ppo_update_changes_parameters_and_returns_metrics():
    torch.manual_seed(4)
    agent = PPOAgent(4, 3, PPOConfig(hidden_size=16, update_epochs=1, minibatch_size=4))
    buffer = RolloutBuffer(8, 4)
    for index in range(8):
        observation = np.full(4, index / 8, dtype=np.float32)
        action, log_prob, value = agent.act(observation)
        buffer.add(observation, action, 1.0 if index == 7 else 0.0, index == 7, value, log_prob)
    buffer.finish(0.0, 0.99, 0.95)
    before = [parameter.detach().clone() for parameter in agent.policy.parameters()]
    metrics = agent.update(buffer)
    assert set(metrics) == {"policy_loss", "value_loss", "entropy", "approx_kl"}
    assert any(not torch.equal(old, new) for old, new in zip(before, agent.policy.parameters()))


def test_checkpoint_round_trip(tmp_path):
    agent = PPOAgent(3, 3, PPOConfig(hidden_size=8))
    path = tmp_path / "agent.pt"
    agent.save(path)
    restored = PPOAgent(3, 3, PPOConfig(hidden_size=8))
    restored.load(path)
    observation = np.zeros(3, dtype=np.float32)
    assert agent.act(observation, deterministic=True)[0] == restored.act(observation, deterministic=True)[0]
