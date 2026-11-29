"""Command line operations for the local IMB model registry."""

import argparse
import json

from imb.ml.model_registry import ModelRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage validated IMB model artifacts")
    parser.add_argument("--root", default="models")
    sub = parser.add_subparsers(dest="command", required=True)
    register = sub.add_parser("register")
    register.add_argument("artifact")
    register.add_argument("--model-name", default="Sentinel")
    register.add_argument("--model-version")
    activate = sub.add_parser("activate")
    activate.add_argument("model_id")
    rollback = sub.add_parser("rollback")
    rollback.add_argument("model_name")
    rollback.add_argument("model_version")
    sub.add_parser("list")
    args = parser.parse_args()
    registry = ModelRegistry(args.root)
    if args.command == "register":
        result = registry.register_artifact(args.artifact, model_name=args.model_name, model_version=args.model_version)
    elif args.command == "activate":
        result = registry.activate(args.model_id)
    elif args.command == "rollback":
        result = registry.rollback(args.model_name, args.model_version)
    else:
        result = registry.list_models()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
