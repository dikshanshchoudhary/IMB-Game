import pandas as pd
from imb.ml.config import SentinelConfig
from imb.ml.dataset import load_csv_dataset
from imb.ml.metrics import evaluate_predictions
from imb.ml.pipeline import build_preprocessor
from imb.ml.splitting import split_frame
from imb.ml.train import train


def test_dataset_loader_normalizes_labels_and_drops_duplicates(tmp_path) -> None:
    path = tmp_path / "sample.csv"
    frame = pd.DataFrame({"feature": [1, 1, 2], "group": ["a", "a", "b"], "Label": ["BENIGN", "BENIGN", "Attack"]})
    frame.to_csv(path, index=False)
    bundle = load_csv_dataset(path, "Label")
    assert bundle.rows == 2
    assert set(bundle.frame["Label"]) == {"benign", "attack"}


def test_group_split_keeps_groups_disjoint() -> None:
    frame = pd.DataFrame({"x": range(20), "group": [f"g{i // 2}" for i in range(20)], "Label": ["benign", "attack"] * 10})
    train, validation, test, strategy = split_frame(frame, "Label", group_column="group", random_state=7)
    assert strategy == "group"
    assert set(train.group).isdisjoint(set(validation.group) | set(test.group))
    assert set(validation.group).isdisjoint(set(test.group))


def test_preprocessor_fits_numeric_and_categorical_features() -> None:
    frame = pd.DataFrame({"numeric": [1.0, None, 3.0], "protocol": ["tcp", "udp", "tcp"], "Label": ["benign", "attack", "benign"]})
    processor, columns = build_preprocessor(frame, "Label")
    transformed = processor.fit_transform(frame.drop(columns=["Label"]), frame["Label"])
    assert columns == ["numeric", "protocol"]
    assert transformed.shape[0] == 3


def test_metrics_include_false_positive_rate_and_confusion_matrix() -> None:
    report = evaluate_predictions(pd.Series(["benign", "attack", "attack"]).to_numpy(), pd.Series(["benign", "benign", "attack"]).to_numpy(), 0.01)
    assert "false_positive_rate" in report
    assert len(report["confusion_matrix"]) == 2


def test_training_smoke_exports_reproducible_artifacts(tmp_path) -> None:
    rows = []
    for index in range(24):
        rows.append({"feature": float(index), "kind": "flow" if index % 2 else "host", "Label": "Benign" if index < 12 else "Attack"})
    source = tmp_path / "sample.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    output = tmp_path / "artifacts"
    metadata = train(SentinelConfig(dataset_name="synthetic-smoke", dataset_version="test", data_path=str(source), label_column="Label", output_dir=str(output), random_state=7))
    assert metadata["test_rows"] > 0
    assert (output / "metadata.json").exists()
    assert (output / "comparison_report.json").exists()
    assert (output / "random_forest.joblib").exists()

