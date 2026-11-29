from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session
from sqlalchemy import select

from app.core.inference_security import inference_rate_limiter, require_inference_key
from app.db.session import get_db
from app.schemas.events import EventHistoryItem, EventIngestRequest, EventProcessResponse
from app.schemas.risk import RiskMethodologyResponse
from app.services.events import EventProcessingService
from app.services.risk import RiskScorer
from app.models.events import AlertRecord, EventRecord, IncidentRecord, PredictionRecord, RiskAssessment
from app.api.v1.routes.detection import service
from imb.ml.model_registry import ModelRegistryError

router = APIRouter(prefix="/events", dependencies=[Depends(require_inference_key)])


@router.post("/ingest", response_model=EventProcessResponse)
def ingest(request: Request, payload: EventIngestRequest, db: Session = Depends(get_db)) -> dict[str, object]:
    inference_rate_limiter.check(request)
    try:
        return EventProcessingService(service().registry).process(payload, db)
    except ModelRegistryError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=422, detail=f"Event processing failed: {exc}") from exc


@router.get("/history", response_model=list[EventHistoryItem])
def history(query: str | None = None, risk_band: str | None = Query(default=None, pattern="^(low|medium|high|critical)$"), limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)) -> list[dict[str, object]]:
    return EventProcessingService(service().registry).history(db, query, risk_band, limit)


@router.get("/risk-methodology", response_model=RiskMethodologyResponse)
def risk_methodology() -> dict[str, object]:
    scorer = RiskScorer()
    return {"methodology_version": scorer.methodology_version, "weights": vars(scorer.weights), "calibrated_probability_warning": "Model probabilities are inputs to a triage heuristic and are not automatically calibrated risk probabilities."}


@router.get("/{event_id}")
def detail(event_id: int, db: Session = Depends(get_db)) -> dict[str, object]:
    event = db.get(EventRecord, event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Event not found")
    prediction = db.scalar(select(PredictionRecord).where(PredictionRecord.event_id == event_id).order_by(PredictionRecord.id.desc()))
    risk = db.scalar(select(RiskAssessment).where(RiskAssessment.event_id == event_id).order_by(RiskAssessment.id.desc()))
    alert = db.scalar(select(AlertRecord).where(AlertRecord.event_id == event_id).order_by(AlertRecord.id.desc()))
    incident = db.scalar(select(IncidentRecord).where(IncidentRecord.incident_key == event.correlation_key))
    return {"event": {"id": event.id, "event_type": event.event_type, "source": event.source, "asset_id": event.asset_id, "severity": event.severity, "asset_importance": event.asset_importance, "payload": event.payload, "normalized_features": event.normalized_features, "status": event.status, "occurred_at": event.occurred_at}, "prediction": {"predicted_class": prediction.predicted_class, "probabilities": prediction.probabilities, "confidence": prediction.confidence, "model_version": prediction.model_version} if prediction else None, "risk": {"score": risk.score, "band": risk.band, "factors": risk.factors} if risk else None, "alert": {"priority": alert.priority, "title": alert.title, "status": alert.status, "explanation": alert.explanation} if alert else None, "incident": {"incident_key": incident.incident_key, "priority": incident.priority, "event_count": incident.event_count, "status": incident.status} if incident else None}
