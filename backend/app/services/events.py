"""Normalize, classify, score, correlate, and persist supported events."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from time import perf_counter
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.events import AlertRecord, EventRecord, IncidentRecord, PredictionRecord, RiskAssessment
from app.schemas.events import EventIngestRequest
from app.services.risk import RiskScorer, alert_priority
from imb.ml.model_registry import ModelRegistry, ModelRegistryError

logger = logging.getLogger(__name__)


class EventProcessingService:
    def __init__(self, registry: Any, scorer: RiskScorer | None = None) -> None:
        self.registry = registry
        self.scorer = scorer or RiskScorer()

    @staticmethod
    def normalize(payload: EventIngestRequest) -> dict[str, Any]:
        features = {str(key).strip().lower().replace(" ", "_"): value for key, value in payload.features.items()}
        context = {str(key).strip().lower().replace(" ", "_"): value for key, value in payload.context.items()}
        return {"event_type": payload.event_type.value, "occurred_at": payload.occurred_at, "source": payload.source.strip(), "asset_id": payload.asset_id.strip(), "severity": payload.severity, "asset_importance": payload.asset_importance, "features": features, "context": context}

    def process(self, payload: EventIngestRequest, db: Session) -> dict[str, Any]:
        normalized = self.normalize(payload)
        correlation_key = f"{normalized['asset_id']}:{normalized['event_type']}"
        event = EventRecord(event_type=normalized["event_type"], occurred_at=normalized["occurred_at"], source=normalized["source"], asset_id=normalized["asset_id"], correlation_key=correlation_key, severity=normalized["severity"], asset_importance=normalized["asset_importance"], payload={"context": normalized["context"]}, normalized_features=normalized["features"], status="ingested")
        db.add(event)
        db.flush()
        active = self.registry.active_model()
        if not active:
            event.status = "prediction_unavailable"
            db.commit()
            raise ModelRegistryError("Event stored but prediction unavailable: no active validated model")
        started = perf_counter()
        try:
            predictions, probabilities = self.registry.predict_with_probabilities(active["model_id"], normalized["features"])
        except Exception:
            event.status = "prediction_failed"
            db.commit()
            logger.exception("Event prediction failed event_id=%s", event.id)
            raise
        processing_ms = (perf_counter() - started) * 1000
        predicted_class = str(predictions[0])
        confidence = max(probabilities.values()) if probabilities else None
        prediction = PredictionRecord(event_id=event.id, model_id=active["model_id"], model_version=active["model_version"], predicted_class=predicted_class, probabilities=probabilities, confidence=confidence, processing_ms=processing_ms)
        db.add(prediction)
        frequency = db.scalar(select(func.count(EventRecord.id)).where(EventRecord.correlation_key == correlation_key, EventRecord.created_at >= datetime.now(timezone.utc) - timedelta(minutes=15))) or 1
        risk = self.scorer.score(predicted_class=predicted_class, probabilities=probabilities, confidence=confidence, severity=normalized["severity"], asset_importance=normalized["asset_importance"], frequency=int(frequency), contextual_risk=float(normalized["context"].get("contextual_risk", 0.0)))
        db.add(RiskAssessment(event_id=event.id, score=risk["score"], band=risk["band"], factors=risk["factors"], methodology_version=self.scorer.methodology_version))
        priority = alert_priority(risk["score"], normalized["severity"])
        alert = None
        if priority:
            alert = AlertRecord(event_id=event.id, title=f"{normalized['event_type'].replace('_', ' ').title()} requires review", priority=priority, explanation=risk["factors"]["explanations"])
            db.add(alert)
        incident = db.scalar(select(IncidentRecord).where(IncidentRecord.incident_key == correlation_key))
        if incident:
            incident.event_count += 1
            incident.last_seen = normalized["occurred_at"]
            if priority and priority_rank(priority) > priority_rank(incident.priority):
                incident.priority = priority
        else:
            incident = IncidentRecord(incident_key=correlation_key, priority=priority or "low", event_count=1, first_seen=normalized["occurred_at"], last_seen=normalized["occurred_at"], summary=f"Correlated {normalized['event_type']} events for asset {normalized['asset_id']}")
            db.add(incident)
        event.status = "processed"
        db.commit()
        db.refresh(event)
        return {"event_id": event.id, "event_type": event.event_type, "predicted_class": predicted_class, "class_probabilities": probabilities, "confidence": confidence, "risk": risk, "alert": {"priority": priority, "title": alert.title} if alert else None, "incident": {"incident_key": incident.incident_key, "priority": incident.priority, "event_count": incident.event_count}, "model_version": active["model_version"], "decision_support_disclaimer": "Risk is a transparent triage heuristic, not a calibrated probability or guaranteed threat verdict. No network action was taken."}

    @staticmethod
    def history(db: Session, query: str | None = None, risk_band: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        stmt = select(EventRecord).order_by(EventRecord.created_at.desc()).limit(limit)
        if query:
            stmt = stmt.where(EventRecord.source.ilike(f"%{query}%") | EventRecord.asset_id.ilike(f"%{query}%"))
        rows = db.scalars(stmt).all()
        output = []
        for event in rows:
            risk = db.scalar(select(RiskAssessment).where(RiskAssessment.event_id == event.id).order_by(RiskAssessment.id.desc()))
            alert = db.scalar(select(AlertRecord).where(AlertRecord.event_id == event.id).order_by(AlertRecord.id.desc()))
            if risk_band and (not risk or risk.band != risk_band):
                continue
            output.append({"event_id": event.id, "event_type": event.event_type, "source": event.source, "asset_id": event.asset_id, "severity": event.severity, "status": event.status, "risk_score": risk.score if risk else None, "risk_band": risk.band if risk else None, "alert_priority": alert.priority if alert else None, "occurred_at": event.occurred_at})
        return output


def priority_rank(value: str) -> int:
    return {"low": 1, "medium": 2, "high": 3, "critical": 4}.get(value, 0)
