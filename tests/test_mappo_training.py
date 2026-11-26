from imb.algorithms import MAPPOConfig
from imb.environment import IMBConfig
from imb.training.mappo_config import MAPPOTrainingConfig
from imb.training.mappo_trainer import MAPPOTrainer


def test_short_mappo_training_writes_checkpoint(tmp_path):
    config = MAPPOTrainingConfig(total_steps=8, rollout_length=8, eval_episodes=1, checkpoint_dir=str(tmp_path / "checkpoints"), log_dir=str(tmp_path / "logs"), environment=IMBConfig(num_nodes=5, max_steps=8), mappo=MAPPOConfig(hidden_size=8, update_epochs=1, minibatch_size=4))
    result = MAPPOTrainer(config).train()
    assert result.steps == 8
    assert (tmp_path / "checkpoints" / "mappo.pt").exists()
    assert "mappo_pair_return_mean" in result.evaluation
