"""CLI for reproducible Sentinel ML V1 training and evaluation."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from imb.ml.config import SentinelConfig
from imb.ml.dataset import load_csv_dataset, write_manifest
from imb.ml.metrics import evaluate_predictions
from imb.ml.pipeline import build_preprocessor, model_factories
from imb.ml.splitting import split_frame


def train(config: SentinelConfig) -> dict[str, object]:
    np.random.seed(config.random_state)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    bundle = load_csv_dataset(config.data_path, config.label_column)
    train_frame, validation_frame, test_frame, split_strategy = split_frame(bundle.frame, config.label_column, group_column=config.group_column, timestamp_column=config.timestamp_column, validation_size=config.validation_size, test_size=config.test_size, random_state=config.random_state)
    feature_drop = list(config.drop_columns)
    x_train, y_train_text = train_frame.drop(columns=[config.label_column]), train_frame[config.label_column]
    x_test, y_test = test_frame.drop(columns=[config.label_column]), test_frame[config.label_column]
    label_encoder = LabelEncoder().fit(y_train_text)
    unseen_test_labels = sorted(set(y_test) - set(label_encoder.classes_))
    if unseen_test_labels:
        raise ValueError(f"Test split contains labels absent from training split: {unseen_test_labels}")
    y_train = label_encoder.transform(y_train_text)
    joblib.dump(label_encoder, output / "label_encoder.joblib")
    preprocessor, raw_features = build_preprocessor(train_frame, config.label_column, feature_drop, config.scale_numeric, config.select_k_best)
    results: dict[str, object] = {}
    for name, estimator in model_factories(config.random_state).items():
        if estimator is None:
            results[name] = {"status": "skipped", "reason": "xgboost is not installed; install the ML extra before training"}
            continue
        model = Pipeline([("preprocessor", clone(preprocessor)), ("model", estimator)])
        started = perf_counter()
        model.fit(x_train, y_train)
        fit_seconds = perf_counter() - started
        inference_started = perf_counter()
        predictions = label_encoder.inverse_transform(np.asarray(model.predict(x_test), dtype=int))
        inference_seconds = perf_counter() - inference_started
        metrics = evaluate_predictions(y_test.to_numpy(), np.asarray(predictions), inference_seconds)
        model_path = output / f"{name}.joblib"
        joblib.dump(model, model_path)
        pd.DataFrame(metrics["confusion_matrix"], index=metrics["labels"], columns=metrics["labels"]).to_csv(output / f"{name}_confusion_matrix.csv")
        results[name] = {"status": "trained", "model_path": str(model_path), "fit_seconds": fit_seconds, **metrics}
    metadata = {"project": "IMB Sentinel ML V1", "trained_at_utc": datetime.now(timezone.utc).isoformat(), "dataset_name": config.dataset_name, "dataset_version": config.dataset_version, "source_url": config.source_url, "label_definition": config.label_definition, "dataset_sha256": bundle.source_sha256, "split_strategy": split_strategy, "random_state": config.random_state, "label_column": config.label_column, "dropped_columns": feature_drop, "raw_feature_columns": raw_features, "class_counts": bundle.frame[config.label_column].value_counts().to_dict(), "train_rows": len(train_frame), "validation_rows": len(validation_frame), "test_rows": len(test_frame), "models": results}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    write_manifest(bundle, output / "dataset_manifest.json", {"dataset_name": config.dataset_name, "dataset_version": config.dataset_version, "split_strategy": split_strategy})
    (output / "comparison_report.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sentinel ML V1 on a verified CSV dataset")
    parser.add_argument("--config", help="Optional YAML configuration file; explicit CLI values override it")
    parser.add_argument("--data-path")
    parser.add_argument("--dataset-name", default="CICIDS2017")
    parser.add_argument("--dataset-version", default="")
    parser.add_argument("--label-column", default="Label")
    parser.add_argument("--output-dir", default="models/sentinel_ml_v1")
    parser.add_argument("--group-column")
    parser.add_argument("--timestamp-column")
    parser.add_argument("--drop-columns", nargs="*", default=[])
    parser.add_argument("--no-scale-numeric", action="store_true")
    parser.add_argument("--select-k-best", default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    values = {}
    if args.config:
        values = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    if args.data_path is not None: values["data_path"] = args.data_path
    if args.dataset_name != "CICIDS2017": values["dataset_name"] = args.dataset_name
    if args.dataset_version != "": values["dataset_version"] = args.dataset_version
    if args.label_column != "Label": values["label_column"] = args.label_column
    if args.output_dir != "models/sentinel_ml_v1": values["output_dir"] = args.output_dir
    if args.group_column is not None: values["group_column"] = args.group_column
    if args.timestamp_column is not None: values["timestamp_column"] = args.timestamp_column
    if args.drop_columns: values["drop_columns"] = tuple(args.drop_columns)
    if args.no_scale_numeric: values["scale_numeric"] = False
    if args.select_k_best != "all": values["select_k_best"] = int(args.select_k_best)
    if args.seed != 42: values["random_state"] = args.seed
    if not values.get("data_path") or not values.get("dataset_version"): parser.error("--data-path and --dataset-version are required unless supplied by --config")
    values["drop_columns"] = tuple(values.get("drop_columns", ()))
    config = SentinelConfig(**values)
    print(json.dumps(train(config), indent=2, default=str))


if __name__ == "__main__":
    main()

