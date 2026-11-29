# IMB Response workflow

IMB Response is an analyst-assistance layer over correlated event incidents. It does not claim that an incident is resolved and it does not execute real-world defensive actions.

## Workflow

1. The event engine correlates events into an `IncidentRecord`.
2. The Response service derives deterministic recommendations from detection class, risk band, severity, asset importance, event source, and Digital Twin context.
3. The analyst reviews the event timeline and rationale.
4. The analyst explicitly approves or rejects each recommendation.
5. An approved recommendation can be executed. Ordinary recommendations are recorded as analyst decisions; the `isolate_virtual_node` action can only mark a matching Digital Twin asset as `simulated_contained`.
6. An incident can be closed only with an actor and a non-empty closure reason. Closure is a workflow state, not proof that a threat was eliminated.
7. Notes, decisions, executions, and closure are written to the response audit log.

## Rule engine

The initial engine is intentionally rule-based and explainable. It always recommends increased monitoring, virtual-asset investigation, simulated-connection review, and human review. High/critical risk or a non-benign detection class adds escalation. Events sourced from `digital-twin:*` additionally receive a simulated-node-isolation recommendation.

Model probabilities are treated as context, not calibrated risk. No recommendation is generated from a probability alone, and no action is automatic.

## API

All endpoints require the configured `X-IMB-API-Key`:

```text
GET  /api/v1/response/incidents
GET  /api/v1/response/incidents/{incident_id}
POST /api/v1/response/incidents/{incident_id}/notes
POST /api/v1/response/incidents/{incident_id}/recommendations/{recommendation_id}/approve
POST /api/v1/response/incidents/{incident_id}/recommendations/{recommendation_id}/reject
POST /api/v1/response/incidents/{incident_id}/recommendations/{recommendation_id}/execute
POST /api/v1/response/incidents/{incident_id}/close
```

Apply the schema migration from `backend` before using the endpoints:

```powershell
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

The React `Incidents` page consumes these endpoints and shows recommendation rationale, approval controls, timeline events, and audit history. The API key is a development boundary; production deployments should replace it with the project's authenticated identity and role system before exposing response controls.
