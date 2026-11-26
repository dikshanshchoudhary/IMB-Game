from imb.training import PPOTrainer, TrainingConfig
from imb.algorithms import PPOConfig
from imb.environment import IMBConfig


def test_short_defender_training_writes_checkpoint_and_evaluates(tmp_path):
    config = TrainingConfig(
        role="defender",
        opponent="rule_based_attacker",
        total_steps=8,
        rollout_length=8,
        eval_episodes=1,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        log_dir=str(tmp_path / "logs"),
        environment=IMBConfig(num_nodes=5, max_steps=8),
        ppo=PPOConfig(hidden_size=8, update_epochs=1, minibatch_size=4),
    )
    result = PPOTrainer(config).train()
    assert result.role == "defender"
    assert result.steps == 8
    assert (tmp_path / "checkpoints" / "defender_ppo.pt").exists()
    assert "mean_return" in result.evaluation
