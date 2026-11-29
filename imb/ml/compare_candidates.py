"""Create a transparent candidate comparison without selecting a winner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _rows(metadata: dict[str, Any], family: str) -> list[dict[str, Any]]:
    rows = []
    entries = metadata.get("models", {})
    for name, entry in entries.items():
        metrics = entry.get("metrics", entry)
        rows.append({"family": family, "algorithm": name, "status": entry.get("status", "unknown"), "precision_macro": metrics.get("precision_macro"), "recall_macro": metrics.get("recall_macro"), "f1_macro": metrics.get("f1_macro"), "false_positive_rate": metrics.get("false_positive_rate"), "roc_auc": metrics.get("roc_auc"), "pr_auc": metrics.get("pr_auc"), "inference_seconds": metrics.get("inference_seconds"), "checkpoint": entry.get("checkpoint", entry.get("model_path"))})
    return rows


def compare(classical_metadata: str | Path, deep_metadata: str | Path, output: str | Path) -> list[dict[str, Any]]:
    classical = json.loads(Path(classical_metadata).read_text(encoding="utf-8"))
    deep = json.loads(Path(deep_metadata).read_text(encoding="utf-8"))
    rows = _rows(classical, "classical") + _rows(deep, "deep_learning")
    Path(output).write_text(json.dumps({"selection_policy": "No model is selected automatically; compare on held-out test data and record the decision.", "candidates": rows}, indent=2, default=str), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare existing classical and IMB DL V1 candidate metadata")
    parser.add_argument("--classical-metadata", required=True)
    parser.add_argument("--deep-metadata", required=True)
    parser.add_argument("--output", default="reports/imb_model_comparison.json")
    args = parser.parse_args()
    print(json.dumps(compare(args.classical_metadata, args.deep_metadata, args.output), indent=2, default=str))


if __name__ == "__main__":
    main()
