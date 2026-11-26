"""CLI entry point for short MAPPO experiments."""

import argparse
import json

from .mappo_config import load_mappo_config
from .mappo_trainer import MAPPOTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train IMB MAPPO with centralized training and decentralized execution")
    parser.add_argument("--config", default="configs/stage4_mappo.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--ppo-attacker-checkpoint", default=None)
    parser.add_argument("--ppo-defender-checkpoint", default=None)
    args = parser.parse_args()
    config = load_mappo_config(args.config)
    if args.device is not None:
        from dataclasses import replace
        config = replace(config, device=args.device)
    if args.ppo_attacker_checkpoint or args.ppo_defender_checkpoint:
        from dataclasses import replace
        config = replace(config, ppo_attacker_checkpoint=args.ppo_attacker_checkpoint, ppo_defender_checkpoint=args.ppo_defender_checkpoint)
    result = MAPPOTrainer(config).train()
    print(json.dumps({"steps": result.steps, "checkpoint": result.checkpoint, "evaluation": result.evaluation}, indent=2))


if __name__ == "__main__":
    main()
