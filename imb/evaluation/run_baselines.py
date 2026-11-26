"""CLI for the Stage 2 baseline comparison."""

import argparse

from imb.agents import RandomAttacker, RandomDefender, RuleBasedAttacker, RuleBasedDefender
from imb.environment import IMBConfig

from .tournament import Matchup, run_tournament


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IMB Stage 2 baseline tournament")
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output-dir", default="reports/stage2")
    args = parser.parse_args()
    matchups = [
        Matchup("random_attacker", RandomAttacker, "random_defender", RandomDefender),
        Matchup("random_attacker", RandomAttacker, "rule_based_defender", RuleBasedDefender),
        Matchup("rule_based_attacker", RuleBasedAttacker, "random_defender", RandomDefender),
        Matchup("rule_based_attacker", RuleBasedAttacker, "rule_based_defender", RuleBasedDefender),
    ]
    result = run_tournament(IMBConfig(), matchups, args.episodes, args.seed)
    result.write_json(f"{args.output_dir}/baseline_results.json")
    result.write_csv(f"{args.output_dir}/episode_metrics.csv")
    result.write_markdown(f"{args.output_dir}/comparison.md")
    print(f"Wrote {len(result.episodes)} episodes across {len(result.summaries)} matchups to {args.output_dir}")


if __name__ == "__main__":
    main()
