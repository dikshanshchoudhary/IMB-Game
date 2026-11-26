"""Dashboard data loading and metric formatting helpers."""

import csv
import json
from pathlib import Path
from typing import Any


def load_json(path: str | Path, default: Any = None) -> Any:
    """Load a JSON artifact without inventing fallback values."""
    source = Path(path)
    if not source.exists():
        return default
    return json.loads(source.read_text(encoding="utf-8"))


def load_csv(path: str | Path) -> list[dict[str, str]]:
    source = Path(path)
    if not source.exists():
        return []
    with source.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def numeric(value: Any, fallback: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def available_report_dirs(root: str | Path = "reports") -> list[Path]:
    path = Path(root)
    if not path.exists():
        return []
    return sorted(item for item in path.iterdir() if item.is_dir())
