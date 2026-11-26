"""Local checkpoint discovery and metadata inspection."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class CheckpointInfo:
    path: str
    kind: str
    observation_size: int | None
    action_count: int | None
    size_bytes: int


def inspect_checkpoint(path: str | Path) -> CheckpointInfo:
    source = Path(path)
    checkpoint: dict[str, Any] = torch.load(source, map_location="cpu", weights_only=False)
    if "actors" in checkpoint:
        kind = "MAPPO"
        action_count = len(checkpoint.get("action_counts", {}))
    elif "policy" in checkpoint:
        kind = "PPO"
        action_count = checkpoint.get("action_count")
    else:
        kind = "Unknown"
        action_count = None
    return CheckpointInfo(str(source), kind, checkpoint.get("observation_size"), action_count, source.stat().st_size)


def discover_checkpoints(root: str | Path = "checkpoints") -> list[CheckpointInfo]:
    directory = Path(root)
    if not directory.exists():
        return []
    output: list[CheckpointInfo] = []
    for path in sorted(directory.rglob("*.pt")):
        try:
            output.append(inspect_checkpoint(path))
        except (OSError, RuntimeError, KeyError, TypeError):
            continue
    return output
