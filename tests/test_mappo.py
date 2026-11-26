import numpy as np
import torch

from imb.algorithms import MAPPOAgent, MAPPOConfig, MultiAgentRolloutBuffer


def test_joint_buffer_computes_per_agent_targets():
    buffer = MultiAgentRolloutBuffer(3, 2, ("attacker", "defender"))
    for index in range(3):
        observations = {"attacker": np.zeros(2, dtype=np.float32), "defender": np.ones(2, dtype=np.float32)}
        buffer.add(observations, {"attacker": 0, "defender": 1}, {"attacker": -0.1, "defender": -0.2}, {"attacker": 1.0, "defender": -1.0}, np.array([0.5, -0.5]), index == 2)
    buffer.finish(np.zeros(2, dtype=np.float32), 0.99, 0.95)
    assert buffer.advantages.shape == (3, 2)
    assert np.isfinite(buffer.returns).all()
    assert buffer.returns[-1].tolist() == [1.0, -1.0]


def test_mappo_updates_actors_and_critic():
    torch.manual_seed(2)
    agent = MAPPOAgent(3, {"attacker": 3, "defender": 3}, MAPPOConfig(hidden_size=8, update_epochs=1, minibatch_size=4))
    buffer = MultiAgentRolloutBuffer(8, 3, ("attacker", "defender"))
    for index in range(8):
        observations = {"attacker": np.full(3, index / 8, dtype=np.float32), "defender": np.full(3, 0.5, dtype=np.float32)}
        actions, log_probs, values = agent.act(observations)
        buffer.add(observations, actions, log_probs, {"attacker": 1.0 if index == 7 else 0.0, "defender": -1.0 if index == 7 else 0.0}, values, index == 7)
    buffer.finish(np.zeros(2, dtype=np.float32), 0.99, 0.95)
    before = [parameter.detach().clone() for parameter in agent.critic.parameters()]
    metrics = agent.update(buffer)
    assert set(metrics) == {"policy_loss", "value_loss", "entropy"}
    assert any(not torch.equal(old, new) for old, new in zip(before, agent.critic.parameters()))


def test_mappo_checkpoint_round_trip(tmp_path):
    agent = MAPPOAgent(3, {"attacker": 3, "defender": 3}, MAPPOConfig(hidden_size=8))
    path = tmp_path / "mappo.pt"
    agent.save(path)
    restored = MAPPOAgent(3, {"attacker": 3, "defender": 3}, MAPPOConfig(hidden_size=8))
    restored.load(path)
    observations = {"attacker": np.zeros(3, dtype=np.float32), "defender": np.ones(3, dtype=np.float32)}
    assert agent.act(observations, deterministic=True)[0] == restored.act(observations, deterministic=True)[0]
