import json

import joblib
from sklearn.dummy import DummyClassifier

from imb.ml.model_registry import ModelRegistry, ModelRegistryError


def _artifact(root, algorithm="random_forest", version="v1"):
    artifact_dir = root / version
    artifact_dir.mkdir(parents=True)
    artifact = artifact_dir / f"{algorithm}.joblib"
    model = DummyClassifier(strategy="most_frequent").fit([[0], [1]], [0, 1])
    joblib.dump(model, artifact)
    metadata = {"dataset_name": "test-dataset", "dataset_version": "1", "dataset_sha256": "dataset", "trained_at_utc": "2026-01-01T00:00:00Z", "raw_feature_columns": ["feature"], "models": {algorithm: {"status": "trained", "f1_macro": 0.5, "precision_macro": 0.5, "recall_macro": 0.5}}}
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return artifact


def test_register_and_activate_requires_real_artifact(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    record = registry.register_artifact(_artifact(tmp_path / "artifacts"), model_version="v1")
    assert record["status"] == "validated"
    active = registry.activate(record["model_id"])
    assert active["status"] == "active"
    assert registry.active_model()["model_id"] == record["model_id"]


def test_activation_fails_when_artifact_changes(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    artifact = _artifact(tmp_path / "artifacts")
    record = registry.register_artifact(artifact)
    artifact.write_bytes(b"tampered")
    try:
        registry.activate(record["model_id"])
    except ModelRegistryError as exc:
        assert "checksum" in str(exc)
    else:
        raise AssertionError("tampered artifact must not activate")


def test_rollback_switches_versions(tmp_path):
    registry = ModelRegistry(tmp_path / "models")
    first = registry.register_artifact(_artifact(tmp_path / "first"), model_version="v1")
    second = registry.register_artifact(_artifact(tmp_path / "second"), model_version="v2")
    registry.activate(second["model_id"])
    restored = registry.rollback("Sentinel", "v1")
    assert restored["model_id"] == first["model_id"]
    assert registry.active_model()["model_id"] == first["model_id"]
