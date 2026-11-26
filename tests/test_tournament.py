from imb.agents import RandomAttacker, RandomDefender, RuleBasedAttacker, RuleBasedDefender
from imb.environment import IMBConfig
from imb.evaluation import Matchup, run_tournament


def matchups():
    return [
        Matchup("random_attacker", RandomAttacker, "random_defender", RandomDefender),
        Matchup("rule_based_attacker", RuleBasedAttacker, "rule_based_defender", RuleBasedDefender),
    ]


def test_tournament_is_reproducible():
    config = IMBConfig(num_nodes=6, max_steps=12)
    first = run_tournament(config, matchups(), episodes_per_matchup=3, seed=20)
    second = run_tournament(config, matchups(), episodes_per_matchup=3, seed=20)
    assert [e.as_dict() for e in first.episodes] == [e.as_dict() for e in second.episodes]
    assert first.summaries == second.summaries


def test_tournament_collects_all_matchups():
    result = run_tournament(IMBConfig(num_nodes=6, max_steps=8), matchups(), episodes_per_matchup=2, seed=1)
    assert len(result.episodes) == 4
    assert len(result.summaries) == 2
    assert all(0.0 <= summary["containment_rate"] <= 1.0 for summary in result.summaries)
