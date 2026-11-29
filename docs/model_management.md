# IMB Model Management System

The model registry is a local-first control plane for Sentinel artifacts. It does not create model records from configuration alone. A model becomes `validated` only when its joblib artifact exists, its metadata contains a matching `trained` algorithm entry and feature schema, and the artifact can be loaded with a `predict` method. Activation also verifies the stored SHA-256 checksum.

## Register a trained artifact

After running [Sentinel ML V1](./sentinel_ml_v1.md), register an algorithm artifact:

```powershell
python -m imb.ml.registry_cli register models/sentinel_ml_v1/random_forest.joblib --model-name Sentinel --model-version sentinel_ml_v1
python -m imb.ml.registry_cli register models/sentinel_ml_v1/xgboost.joblib --model-name Sentinel --model-version sentinel_ml_v1
```

If validation fails, the command exits without writing a model record. The registry file is `models/registry.json`; large joblib files remain in their existing artifact directory.

## Inspect and activate

```powershell
python -m imb.ml.registry_cli list
python -m imb.ml.registry_cli activate sentinel/sentinel_ml_v1/random_forest
python -m imb.ml.registry_cli rollback Sentinel sentinel_ml_v1
```

The API exposes the same state at `GET /api/v1/models`, comparison data at `GET /api/v1/models/compare`, activation at `POST /api/v1/models/{model_id}/activate`, and validated inference at `POST /api/v1/models/{model_id}/predict` with a JSON body such as `{"features": {"feature_name": 1.0}}`. Inference rejects missing feature columns and checksum changes.

## Lifecycle

`validated` → `active` → `validated` is the normal lifecycle. A replacement activation deactivates the previous model for the same model name. Missing, tampered, malformed, or unloadable artifacts cannot be activated. The frontend intentionally shows an empty registry when no validated artifact is present.

## Verification

```powershell
python -m pytest -q tests/test_model_registry.py tests/test_sentinel_ml.py backend/tests
cd frontend
npm.cmd run build
```

The registry stores evaluation metrics produced by the training pipeline; it never invents metrics or model versions.
