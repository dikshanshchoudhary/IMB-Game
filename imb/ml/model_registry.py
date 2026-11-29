"""Validated filesystem model registry for IMB Sentinel artifacts.

The registry is intentionally local-first. It stores only metadata and paths in
``registry.json``; large model files remain in the artifact directory. Loading
joblib files is restricted to trusted locally-produced artifacts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import numbers
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


class ModelRegistryError(ValueError):
    """Raised when an artifact cannot be safely registered or activated."""


@dataclass
class ModelRecord:
    model_id: str
    model_name: str
    model_version: str
    algorithm: str
    dataset: dict[str, Any]
    training_date: str
    feature_schema: list[str]
    preprocessing_version: str
    evaluation_metrics: dict[str, Any]
    artifact_location: str
    artifact_sha256: str
    status: str
    validation_errors: list[str]
    registered_at: str


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRegistry:
    def __init__(self, root: str | Path = "models") -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "registry.json"

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema_version": 1, "models": [], "active_model_ids": {}}
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ModelRegistryError(f"Registry is not valid JSON: {self.path}") from exc
        if not isinstance(value, dict) or not isinstance(value.get("models", []), list):
            raise ModelRegistryError("Registry has an invalid schema")
        value.setdefault("active_model_ids", {})
        return value

    def _write(self, value: dict[str, Any]) -> None:
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
        temporary.replace(self.path)

    def list_models(self, model_name: str | None = None) -> list[dict[str, Any]]:
        records = self._read()["models"]
        if model_name:
            records = [record for record in records if record["model_name"] == model_name]
        return sorted(records, key=lambda item: (item["model_name"], item["model_version"], item["algorithm"]))

    def active_model(self, model_name: str = "Sentinel") -> dict[str, Any] | None:
        state = self._read()
        active_id = state.get("active_model_ids", {}).get(model_name)
        return next((record for record in state["models"] if record["model_id"] == active_id), None)

    def validate_artifact(self, artifact_path: str | Path, metadata_path: str | Path | None = None) -> tuple[dict[str, Any], list[str]]:
        artifact = Path(artifact_path).resolve()
        errors: list[str] = []
        if not artifact.exists() or not artifact.is_file():
            return {}, [f"Artifact does not exist: {artifact}"]
        metadata_file = Path(metadata_path).resolve() if metadata_path else artifact.parent / "metadata.json"
        if not metadata_file.exists():
            errors.append(f"Metadata does not exist: {metadata_file}")
            return {}, errors
        try:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}, [f"Metadata is not valid JSON: {metadata_file}"]
        algorithm = artifact.stem
        model_entry = metadata.get("models", {}).get(algorithm)
        if not isinstance(model_entry, dict) or model_entry.get("status") != "trained":
            errors.append(f"Metadata has no trained entry for algorithm {algorithm!r}")
        if not metadata.get("raw_feature_columns"):
            errors.append("Metadata does not contain raw_feature_columns")
        try:
            loaded = joblib.load(artifact)
            if not hasattr(loaded, "predict"):
                errors.append("Loaded artifact does not expose predict")
        except Exception as exc:  # joblib may raise model/library-specific exceptions
            errors.append(f"Artifact failed to load: {type(exc).__name__}: {exc}")
        return metadata, errors

    def register_artifact(self, artifact_path: str | Path, *, metadata_path: str | Path | None = None, model_name: str = "Sentinel", model_version: str | None = None, preprocessing_version: str = "imb.ml.pipeline:v1") -> dict[str, Any]:
        artifact = Path(artifact_path).resolve()
        metadata, errors = self.validate_artifact(artifact, metadata_path)
        if errors:
            raise ModelRegistryError("Artifact validation failed: " + "; ".join(errors))
        algorithm = artifact.stem
        version = model_version or artifact.parent.name
        model_id = f"{model_name.lower().replace(' ', '-')}/{version}/{algorithm}"
        relative_artifact = str(artifact.relative_to(self.root)) if artifact.is_relative_to(self.root) else str(artifact)
        model_metrics = metadata["models"][algorithm]
        record = ModelRecord(model_id=model_id, model_name=model_name, model_version=version, algorithm=algorithm, dataset={"name": metadata.get("dataset_name"), "version": metadata.get("dataset_version"), "sha256": metadata.get("dataset_sha256")}, training_date=str(metadata.get("trained_at_utc", "")), feature_schema=list(metadata["raw_feature_columns"]), preprocessing_version=preprocessing_version, evaluation_metrics=model_metrics, artifact_location=relative_artifact, artifact_sha256=_sha256(artifact), status="validated", validation_errors=[], registered_at=datetime.now(timezone.utc).isoformat())
        state = self._read()
        state["models"] = [item for item in state["models"] if item["model_id"] != model_id]
        state["models"].append(asdict(record))
        self._write(state)
        return asdict(record)

    def _get(self, model_id: str) -> dict[str, Any]:
        record = next((item for item in self._read()["models"] if item["model_id"] == model_id), None)
        if not record:
            raise ModelRegistryError(f"Unknown model: {model_id}")
        return record

    def activate(self, model_id: str) -> dict[str, Any]:
        state = self._read()
        record = next((item for item in state["models"] if item["model_id"] == model_id), None)
        if record is None:
            raise ModelRegistryError(f"Unknown model: {model_id}")
        artifact = Path(record["artifact_location"])
        if not artifact.is_absolute():
            artifact = self.root / artifact
        if not artifact.exists() or _sha256(artifact) != record["artifact_sha256"]:
            raise ModelRegistryError("Activation refused: artifact is missing or its checksum changed")
        if record["status"] not in {"validated", "active"}:
            raise ModelRegistryError(f"Activation refused for status {record['status']!r}")
        for item in state["models"]:
            if item["model_name"] == record["model_name"] and item["status"] == "active":
                item["status"] = "validated"
        record["status"] = "active"
        state["active_model_ids"][record["model_name"]] = model_id
        self._write(state)
        return record

    def deactivate(self, model_name: str = "Sentinel") -> None:
        state = self._read()
        active_id = state.get("active_model_ids", {}).pop(model_name, None)
        for item in state["models"]:
            if item["model_id"] == active_id:
                item["status"] = "validated"
        self._write(state)

    def rollback(self, model_name: str, model_version: str) -> dict[str, Any]:
        candidates = [item for item in self.list_models(model_name) if item["model_version"] == model_version]
        if not candidates:
            raise ModelRegistryError(f"No validated model version {model_version!r} for {model_name!r}")
        return self.activate(candidates[0]["model_id"])

    def compare(self, model_name: str | None = None) -> list[dict[str, Any]]:
        records = self.list_models(model_name)
        return [{"model_id": item["model_id"], "model_version": item["model_version"], "algorithm": item["algorithm"], "status": item["status"], "f1_macro": item["evaluation_metrics"].get("f1_macro"), "precision_macro": item["evaluation_metrics"].get("precision_macro"), "recall_macro": item["evaluation_metrics"].get("recall_macro"), "false_positive_rate": item["evaluation_metrics"].get("false_positive_rate"), "inference_seconds": item["evaluation_metrics"].get("inference_seconds") } for item in records]

    def load(self, model_id: str) -> Any:
        record = self._get(model_id)
        artifact = Path(record["artifact_location"])
        if not artifact.is_absolute():
            artifact = self.root / artifact
        if not artifact.exists() or _sha256(artifact) != record["artifact_sha256"]:
            raise ModelRegistryError("Model load refused: artifact is missing or checksum changed")
        return joblib.load(artifact)

    def predict(self, model_id: str, features: dict[str, Any]) -> Any:
        record = self._get(model_id)
        self._validate_feature_keys(record, features)
        return self.load(model_id).predict(pd.DataFrame([features])).tolist()

    def predict_with_probabilities(self, model_id: str, features: dict[str, Any]) -> tuple[Any, dict[str, float] | None]:
        record = self._get(model_id)
        self._validate_feature_keys(record, features)
        model = self.load(model_id)
        frame = pd.DataFrame([features], columns=record["feature_schema"])
        prediction = model.predict(frame).tolist()
        probabilities = None
        if hasattr(model, "predict_proba"):
            values = model.predict_proba(frame)[0]
            classes = getattr(model, "classes_", range(len(values)))
            probabilities = {str(label): float(probability) for label, probability in zip(classes, values)}
        return prediction, probabilities

    @staticmethod
    def _validate_feature_keys(record: dict[str, Any], features: dict[str, Any]) -> None:
        supported = set(record["feature_schema"])
        supplied = set(features)
        missing = sorted(supported - supplied)
        extra = sorted(supplied - supported)
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing features: {missing}")
            if extra:
                details.append(f"unsupported features: {extra}")
            raise ModelRegistryError("Input feature schema mismatch; " + "; ".join(details))
        invalid_values = [name for name, value in features.items() if isinstance(value, (dict, list, tuple, set)) or (isinstance(value, numbers.Real) and not math.isfinite(float(value)))]
        if invalid_values:
            raise ModelRegistryError(f"Input contains unsupported or non-finite values: {sorted(invalid_values)}")
