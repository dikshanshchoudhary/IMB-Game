"""CLI entry point for short independent PPO runs."""

import argparse
import json
from dataclasses import replace

from .config import load_training_config
from .trainer import PPOTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one IMB role with independent PPO")
    parser.add_argument("--config", default="configs/stage3_ppo.yaml")
    parser.add_argument("--role", choices=["attacker", "defender"], default=None)
    parser.add_argument("--opponent", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    config = load_training_config(args.config)
    config = replace(config, role=args.role or config.role, opponent=args.opponent or config.opponent, device=args.device or config.device)
    result = PPOTrainer(config).train()
    print(json.dumps({"role": result.role, "steps": result.steps, "checkpoint": result.checkpoint, "evaluation": result.evaluation}, indent=2))


if __name__ == "__main__":
    main()
