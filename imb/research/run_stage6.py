"""Standalone CLI for rigorous Stage 6 evaluation."""

import argparse

from imb.environment import IMBConfig
from imb.experiments.stage5 import RandomAttacker, RandomDefender, RuleBasedAttacker, RuleBasedDefender, default_scenarios, make_mappo_factory, make_ppo_factory

from .evaluation import EvaluationConfig, evaluate_policies
from .plotting import plot_research_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IMB Stage 6 multi-seed research evaluation")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--episodes-per-seed", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--output-dir", default="reports/stage6")
    parser.add_argument("--ppo-attacker-checkpoint")
    parser.add_argument("--ppo-defender-checkpoint")
    parser.add_argument("--mappo-checkpoint")
    args = parser.parse_args()
    matchups = [("random_rule", RandomAttacker, "rule_based_defender", RuleBasedDefender), ("rule_random", RuleBasedAttacker, "random_defender", RandomDefender), ("rule_rule", RuleBasedAttacker, "rule_based_defender", RuleBasedDefender), ("random_random", RandomAttacker, "random_defender", RandomDefender)]
    checkpoint_paths = [path for path in (args.ppo_attacker_checkpoint, args.ppo_defender_checkpoint, args.mappo_checkpoint) if path]
    base = IMBConfig()
    if checkpoint_paths:
        import torch
        metadata = torch.load(checkpoint_paths[0], map_location="cpu", weights_only=False)
        base = IMBConfig(num_nodes=int(metadata["observation_size"]) - 5)
    if args.ppo_attacker_checkpoint and args.ppo_defender_checkpoint:
        matchups.append(("ppo_pair", make_ppo_factory(args.ppo_attacker_checkpoint, "attacker"), "ppo_defender", make_ppo_factory(args.ppo_defender_checkpoint, "defender")))
    if args.mappo_checkpoint:
        matchups.append(("mappo_pair", make_mappo_factory(args.mappo_checkpoint, "attacker"), "mappo_defender", make_mappo_factory(args.mappo_checkpoint, "defender")))
    config = EvaluationConfig(episodes_per_seed=args.episodes_per_seed, bootstrap_samples=args.bootstrap_samples)
    result = evaluate_policies(default_scenarios(base), matchups, config, [config.seed + index for index in range(args.seeds)])
    result.write(args.output_dir)
    plot_research_results(result, args.output_dir)
    print(f"Wrote {len(result.rows)} episodes, {len(result.summaries)} summaries, and {len(result.comparisons)} comparisons to {args.output_dir}")


if __name__ == "__main__":
    main()
