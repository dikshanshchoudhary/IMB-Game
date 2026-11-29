"""CLI for additive IMB DL V1 classifier and normal-only autoencoder training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
try:
    import torch
except (ImportError, OSError) as exc:  # pragma: no cover - depends on the selected environment
    raise RuntimeError("PyTorch could not be loaded in the active environment. Install torch and check Windows application-control policy for torch DLLs.") from exc

from imb.ml.dataset import load_csv_dataset
from imb.ml.deep_learning import DeepLearningConfig, train_candidates
from imb.ml.splitting import split_frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch classifier and normal-only autoencoder candidates")
    parser.add_argument("--config")
    parser.add_argument("--data-path")
    parser.add_argument("--label-column", default="Label")
    parser.add_argument("--output-dir", default="models/imb_dl_v1")
    parser.add_argument("--drop-columns", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--dataset-name", default="CICIDS2017")
    parser.add_argument("--dataset-version", default="unrecorded")
    parser.add_argument("--group-column")
    parser.add_argument("--timestamp-column")
    args = parser.parse_args()
    print(json.dumps({"pytorch_version": torch.__version__, "cuda_available": torch.cuda.is_available()}, indent=2))
    values = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    values = values or {}
    for name in ("data_path", "label_column", "output_dir", "seed", "epochs", "batch_size", "device", "dataset_name", "dataset_version", "group_column", "timestamp_column", "drop_columns"):
        value = getattr(args, name)
        if value not in (None, [], "") and value != parser.get_default(name):
            values[name] = value
    if not values.get("data_path"):
        parser.error("--data-path is required unless supplied by --config")
    bundle = load_csv_dataset(values["data_path"], values.get("label_column", "Label"))
    label_column = values.get("label_column", "Label")
    seed = int(values.get("seed", 42))
    train_frame, validation_frame, test_frame, split_strategy = split_frame(bundle.frame, label_column, group_column=values.get("group_column"), timestamp_column=values.get("timestamp_column"), random_state=seed)
    config = DeepLearningConfig(seed=seed, epochs=int(values.get("epochs", 30)), batch_size=int(values.get("batch_size", 64)), device=values.get("device", "auto"))
    output_dir = values.get("output_dir", "models/imb_dl_v1")
    result = train_candidates(train_frame, validation_frame, test_frame, label_column, output_dir, tuple(values.get("drop_columns", [])), config)
    result["dataset"] = {"name": values.get("dataset_name", "CICIDS2017"), "version": values.get("dataset_version", "unrecorded"), "sha256": bundle.source_sha256, "split_strategy": split_strategy}
    Path(output_dir, "metadata.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
