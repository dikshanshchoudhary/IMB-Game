# Sentinel Detection Inference

The FastAPI detection service uses the active artifact from the validated Sentinel model registry. It never falls back to a random, hardcoded, or unvalidated model. If no active model exists, health reports `unavailable` and prediction returns an error without storing a record.

## Configure and migrate

Copy [.env.example](../.env.example) to `.env` and replace both development secrets. Apply the database migration before using history or prediction:

```powershell
cd backend
alembic upgrade head
python -m uvicorn app.main:app --reload --port 8000
```

The frontend uses `VITE_API_URL` and `VITE_INFERENCE_API_KEY`. The API expects the same value in the `X-IMB-API-Key` header. This is an API-key foundation for the local product phase; production deployments should put the service behind the platform identity provider and a managed secret store.

## Endpoints

All detection endpoints require `X-IMB-API-Key`.

```powershell
$headers = @{ "X-IMB-API-Key" = "replace-with-a-long-inference-api-key" }
Invoke-RestMethod http://localhost:8000/api/v1/detection/health -Headers $headers
Invoke-RestMethod http://localhost:8000/api/v1/detection/models -Headers $headers
Invoke-RestMethod "http://localhost:8000/api/v1/detection/history?limit=25" -Headers $headers
```

Prediction accepts only the exact feature schema recorded for the active model. Missing or extra columns are rejected. A successful response includes the predicted class, probabilities when the estimator supports `predict_proba`, model version, processing time, model-derived indicators, and a decision-support disclaimer.

```powershell
$body = @{ features = @{ feature_a = 1.0; feature_b = "tcp" } } | ConvertTo-Json
Invoke-RestMethod http://localhost:8000/api/v1/detection/predict -Method Post -Headers $headers -ContentType "application/json" -Body $body
```

The exact feature names must come from the registered model's `feature_schema`; the example names above are placeholders and are not accepted unless the model metadata contains them. Requests are capped by `IMB_INFERENCE_MAX_PAYLOAD_BYTES` and rate-limited by client address.

## Stored history

The `detection_records` table stores model ID, predicted class, probabilities, model-derived indicators, processing time, timestamp, and a SHA-256 hash of the submitted feature object. Raw feature values are not stored by default.

Run the focused verification suite:

```powershell
python -m pytest -q backend/tests tests/test_model_registry.py tests/test_sentinel_ml.py
cd frontend
npm.cmd run build
```
