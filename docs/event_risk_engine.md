# Event Processing and Risk Assessment

The event engine accepts supported simulated event categories, normalizes their feature keys, validates them through the active Sentinel model registry, stores the event, evaluates the model, computes a transparent triage score, creates an alert when thresholds are met, and correlates events into an incident by `asset_id:event_type`.

## Risk methodology

Risk is a heuristic triage score from 0 to 100, not a calibrated probability. The default weighted factors are model signal (0.30), event severity (0.20), asset importance (0.15), correlated-event frequency (0.15), model confidence (0.10), and bounded contextual risk (0.10). Uncertainty is recorded as `1 - confidence` and included in explanations. Bands are low `<40`, medium `40–64.99`, high `65–84.99`, and critical `>=85`.

Alerts are advisory records only; the engine does not block traffic, isolate assets, or execute response actions.

## API

All event endpoints require `X-IMB-API-Key`:

```powershell
cd backend
alembic upgrade head
python -m uvicorn app.main:app --reload --port 8000
```

Ingest a supported simulated event:

```powershell
$headers = @{ "X-IMB-API-Key" = "replace-with-a-long-inference-api-key" }
$body = @{ event_type = "suspicious_connection"; source = "simulator"; asset_id = "asset-1"; severity = 70; asset_importance = 80; features = @{ feature_a = 1.0 }; context = @{ contextual_risk = 0.2 } } | ConvertTo-Json
Invoke-RestMethod http://localhost:8000/api/v1/events/ingest -Method Post -Headers $headers -ContentType "application/json" -Body $body
```

The `features` keys must exactly match the active model's registered schema. Related endpoints are `GET /api/v1/events/history`, `GET /api/v1/events/{event_id}`, and `GET /api/v1/events/risk-methodology`.

## Verification

```powershell
python -m pytest -q backend/tests tests/test_model_registry.py tests/test_sentinel_ml.py
cd frontend
npm.cmd run build
```
