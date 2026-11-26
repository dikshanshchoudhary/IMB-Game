from imb.environment import IMBConfig
from imb.experiments.stage5 import builtin_matchups, default_scenarios
from imb.research.evaluation import EvaluationConfig, evaluate_policies


def test_research_evaluation_is_reproducible(tmp_path):
    config = EvaluationConfig(episodes_per_seed=1, bootstrap_samples=100, seed=7)
    scenarios = default_scenarios(IMBConfig(num_nodes=6, max_steps=8))[:2]
    first = evaluate_policies(scenarios, builtin_matchups()[:2], config, [7, 8])
    second = evaluate_policies(scenarios, builtin_matchups()[:2], config, [7, 8])
    assert first.rows == second.rows
    assert first.summaries == second.summaries
    assert first.comparisons == second.comparisons
    first.write(tmp_path / "research")
    assert (tmp_path / "research" / "comparisons.json").exists()


def test_evaluation_counts_all_axes():
    result = evaluate_policies(default_scenarios(IMBConfig(num_nodes=6, max_steps=8))[:1], builtin_matchups()[:1], EvaluationConfig(episodes_per_seed=2, bootstrap_samples=50), [1, 2])
    assert len(result.rows) == 4
    assert result.summaries[0]["seeds"] == 2
