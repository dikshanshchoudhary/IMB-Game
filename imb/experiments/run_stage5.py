"""CLI for small Stage 5 robustness and opponent-pool experiments."""

import argparse

import torch

from imb.environment import IMBConfig

from .plotting import plot_summary
from .stage5 import builtin_matchups, default_scenarios, make_mappo_factory, make_ppo_factory, run_robustness_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IMB Stage 5 robustness experiments")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output-dir", default="reports/stage5")
    parser.add_argument("--ppo-attacker-checkpoint")
    parser.add_argument("--ppo-defender-checkpoint")
    parser.add_argument("--mappo-checkpoint")
    args = parser.parse_args()
    matchups = builtin_matchups()
    if args.ppo_attacker_checkpoint and args.ppo_defender_checkpoint:
        matchups.append(("ppo_pair", make_ppo_factory(args.ppo_attacker_checkpoint, "attacker"), "ppo_defender", make_ppo_factory(args.ppo_defender_checkpoint, "defender")))
    if args.mappo_checkpoint:
        matchups.append(("mappo_pair", make_mappo_factory(args.mappo_checkpoint, "attacker"), "mappo_defender", make_mappo_factory(args.mappo_checkpoint, "defender")))
    base_config = IMBConfig()
    checkpoint_paths = [path for path in (args.ppo_attacker_checkpoint, args.ppo_defender_checkpoint, args.mappo_checkpoint) if path]
    if checkpoint_paths:
        metadata = torch.load(checkpoint_paths[0], map_location="cpu", weights_only=False)
        observation_size = int(metadata["observation_size"])
        inferred_nodes = observation_size - 5
        if inferred_nodes < 3:
            raise ValueError("checkpoint observation size is incompatible with the IMB observation format")
        base_config = IMBConfig(num_nodes=inferred_nodes)
    result = run_robustness_experiment(default_scenarios(base_config, args.seed), matchups, args.episodes, [args.seed + index for index in range(args.episodes)])
    result.write(args.output_dir)
    plot_summary(result, f"{args.output_dir}/robustness_rates.png")
    print(f"Wrote {len(result.rows)} episodes and {len(result.summaries())} summaries to {args.output_dir}")


if __name__ == "__main__":
    main()
