"""Explainable, approval-gated response workflow for IMB incidents."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.digital_twin import VirtualAsset
from app.models.events import EventRecord, IncidentRecord, PredictionRecord, RiskAssessment
from app.models.response import InvestigationNote, ResponseAuditLog, ResponseRecommendation


class ResponseNotFound(LookupError):
    pass


class ResponseConflict(ValueError):
    pass


class ResponseService:
    ACTIONS = {"increase_monitoring", "investigate_virtual_asset", "review_simulated_connection", "isolate_virtual_node", "escalate_incident", "request_human_review"}

    @staticmethod
    def incident(db: Session, incident_id: int) -> IncidentRecord:
        incident = db.get(IncidentRecord, incident_id)
        if not incident:
            raise ResponseNotFound("Incident not found")
        return incident

    def _latest_context(self, db: Session, incident: IncidentRecord) -> dict[str, Any]:
        event = db.scalar(select(EventRecord).where(EventRecord.correlation_key == incident.incident_key).order_by(EventRecord.id.desc()))
        if not event:
            return {}
        prediction = db.scalar(select(PredictionRecord).where(PredictionRecord.event_id == event.id).order_by(PredictionRecord.id.desc()))
        risk = db.scalar(select(RiskAssessment).where(RiskAssessment.event_id == event.id).order_by(RiskAssessment.id.desc()))
        return {"event_id": event.id, "event_type": event.event_type, "asset_id": event.asset_id, "asset_importance": event.asset_importance, "severity": event.severity, "predicted_class": prediction.predicted_class if prediction else None, "confidence": prediction.confidence if prediction else None, "risk_score": risk.score if risk else None, "risk_band": risk.band if risk else None, "source": event.source}

    def ensure_recommendations(self, db: Session, incident_id: int) -> list[ResponseRecommendation]:
        incident = self.incident(db, incident_id)
        existing = db.scalars(select(ResponseRecommendation).where(ResponseRecommendation.incident_id == incident_id).order_by(ResponseRecommendation.id)).all()
        if existing:
            return existing
        context = self._latest_context(db, incident)
        risk_band = context.get("risk_band", incident.priority)
        predicted = str(context.get("predicted_class") or "unknown").lower()
        asset_id = context.get("asset_id")
        candidates = [("increase_monitoring", "Increase monitoring", "Increase simulated observation around the affected asset while the incident is investigated.", "medium"), ("investigate_virtual_asset", "Investigate virtual asset", f"Review the event timeline and configuration for virtual asset {asset_id or 'identified in the event'}.", "medium"), ("review_simulated_connection", "Review simulated connection", "Inspect the declarative connection context associated with the correlated event; no connection will be changed.", "medium"), ("request_human_review", "Request human review", "A human decision is required before any containment recommendation can be executed.", "high")]
        if predicted not in {"benign", "normal", "normal_network"} or risk_band in {"high", "critical"}:
            candidates.append(("escalate_incident", "Escalate incident", "Detection class or risk band warrants escalation for analyst review.", "high"))
        if str(context.get("source", "")).startswith("digital-twin:"):
            candidates.append(("isolate_virtual_node", "Temporarily isolate virtual node", "Containment is available only as a simulated Digital Twin state change and requires explicit approval.", "high"))
        for action, title, rationale, priority in candidates:
            db.add(ResponseRecommendation(incident_id=incident_id, action=action, title=title, rationale=rationale, priority=priority, status="pending", requires_human_approval=True, context=context))
        db.commit()
        return db.scalars(select(ResponseRecommendation).where(ResponseRecommendation.incident_id == incident_id).order_by(ResponseRecommendation.id)).all()

    def list_incidents(self, db: Session) -> list[dict[str, Any]]:
        return [{"id": i.id, "incident_key": i.incident_key, "priority": i.priority, "status": i.status, "event_count": i.event_count, "summary": i.summary, "last_seen": i.last_seen} for i in db.scalars(select(IncidentRecord).order_by(IncidentRecord.last_seen.desc())).all()]

    def detail(self, db: Session, incident_id: int) -> dict[str, Any]:
        incident = self.incident(db, incident_id)
        recs = self.ensure_recommendations(db, incident_id)
        events = db.scalars(select(EventRecord).where(EventRecord.correlation_key == incident.incident_key).order_by(EventRecord.occurred_at)).all()
        notes = db.scalars(select(InvestigationNote).where(InvestigationNote.incident_id == incident_id).order_by(InvestigationNote.created_at)).all()
        audit = db.scalars(select(ResponseAuditLog).where(ResponseAuditLog.incident_id == incident_id).order_by(ResponseAuditLog.created_at)).all()
        return {"incident": {"id": incident.id, "incident_key": incident.incident_key, "priority": incident.priority, "status": incident.status, "event_count": incident.event_count, "summary": incident.summary, "first_seen": incident.first_seen, "last_seen": incident.last_seen}, "events": [{"id": e.id, "event_type": e.event_type, "asset_id": e.asset_id, "severity": e.severity, "status": e.status, "occurred_at": e.occurred_at} for e in events], "recommendations": [{"id": r.id, "action": r.action, "title": r.title, "rationale": r.rationale, "priority": r.priority, "status": r.status, "requires_human_approval": r.requires_human_approval, "context": r.context} for r in recs], "notes": [{"id": n.id, "author": n.author, "body": n.body, "created_at": n.created_at} for n in notes], "audit": [{"id": a.id, "actor": a.actor, "action": a.action, "details": a.details, "created_at": a.created_at} for a in audit]}

    def note(self, db: Session, incident_id: int, author: str, body: str) -> None:
        self.incident(db, incident_id)
        db.add(InvestigationNote(incident_id=incident_id, author=author, body=body))
        self._audit(db, incident_id, None, author, "note_added", {"body_length": len(body)})
        db.commit()

    def decide(self, db: Session, incident_id: int, recommendation_id: int, actor: str, approve: bool, reason: str) -> dict[str, Any]:
        self.incident(db, incident_id)
        recommendation = db.get(ResponseRecommendation, recommendation_id)
        if not recommendation or recommendation.incident_id != incident_id:
            raise ResponseNotFound("Recommendation not found")
        if recommendation.status not in {"pending", "approved"}:
            raise ResponseConflict("Recommendation is already decided")
        recommendation.status = "approved" if approve else "rejected"
        recommendation.decided_at = datetime.now(timezone.utc)
        self._audit(db, incident_id, recommendation.id, actor, "recommendation_approved" if approve else "recommendation_rejected", {"reason": reason})
        db.commit()
        return {"id": recommendation.id, "status": recommendation.status}

    def execute(self, db: Session, incident_id: int, recommendation_id: int, actor: str) -> dict[str, Any]:
        incident = self.incident(db, incident_id)
        recommendation = db.get(ResponseRecommendation, recommendation_id)
        if not recommendation or recommendation.incident_id != incident_id:
            raise ResponseNotFound("Recommendation not found")
        if recommendation.status != "approved":
            raise ResponseConflict("Recommendation requires explicit approval before execution")
        if recommendation.action == "isolate_virtual_node":
            asset_key = recommendation.context.get("asset_id")
            asset = db.scalar(select(VirtualAsset).where(VirtualAsset.asset_key == asset_key))
            if not asset:
                raise ResponseConflict("Containment target is not a known Digital Twin asset")
            asset.state = "simulated_contained"
            result = "Virtual asset marked simulated_contained"
        else:
            result = "Recommendation recorded; no automated external action was taken"
        recommendation.status = "executed"
        self._audit(db, incident_id, recommendation.id, actor, "recommendation_executed", {"result": result})
        db.commit()
        return {"status": recommendation.status, "result": result, "disclaimer": "No real-world action was executed."}

    def close(self, db: Session, incident_id: int, actor: str, reason: str) -> None:
        incident = self.incident(db, incident_id)
        if not reason.strip():
            raise ResponseConflict("A closure reason is required")
        incident.status = "closed"
        self._audit(db, incident_id, None, actor, "incident_closed", {"reason": reason})
        db.commit()

    @staticmethod
    def _audit(db: Session, incident_id: int, recommendation_id: int | None, actor: str, action: str, details: dict[str, Any]) -> None:
        db.add(ResponseAuditLog(incident_id=incident_id, recommendation_id=recommendation_id, actor=actor, action=action, details=details))
