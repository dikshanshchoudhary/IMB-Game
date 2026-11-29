from datetime import datetime, timezone

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.models.digital_twin import VirtualAsset
from app.models.events import AlertRecord, EventRecord, IncidentRecord, PredictionRecord, RiskAssessment
from app.models.response import InvestigationNote, ResponseAuditLog, ResponseRecommendation
from app.services.response import ResponseConflict, ResponseService


def db_session():
    engine = create_engine("sqlite:///:memory:")
    tables = [EventRecord.__table__, PredictionRecord.__table__, RiskAssessment.__table__, AlertRecord.__table__, IncidentRecord.__table__, VirtualAsset.__table__, InvestigationNote.__table__, ResponseRecommendation.__table__, ResponseAuditLog.__table__]
    Base.metadata.create_all(engine, tables=tables)
    return Session(engine)


def seed_incident(db, source="digital-twin:test"):
    occurred_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    event = EventRecord(event_type="suspicious_connection", occurred_at=occurred_at, source=source, asset_id="server-1", correlation_key="server-1:suspicious_connection", severity=90, asset_importance=95, payload={}, normalized_features={}, status="processed")
    db.add(event)
    db.flush()
    db.add(PredictionRecord(event_id=event.id, model_id="test", model_version="v1", predicted_class="attack", probabilities={"attack": 0.9}, confidence=0.9, processing_ms=1))
    db.add(RiskAssessment(event_id=event.id, score=90, band="critical", factors={}, methodology_version="v1"))
    incident = IncidentRecord(incident_key=event.correlation_key, priority="critical", status="open", event_count=1, first_seen=event.occurred_at, last_seen=event.occurred_at, summary="Suspicious connection")
    db.add(incident)
    db.commit()
    db.refresh(incident)
    return incident


def test_recommendations_are_explainable_and_include_twin_containment():
    with db_session() as db:
        incident = seed_incident(db)
        recommendations = ResponseService().ensure_recommendations(db, incident.id)
        assert recommendations
        containment = next(item for item in recommendations if item.action == "isolate_virtual_node")
        assert containment.requires_human_approval is True
        assert containment.rationale


def test_containment_requires_approval_and_changes_only_virtual_asset_state():
    with db_session() as db:
        incident = seed_incident(db)
        db.add(VirtualAsset(topology_id=1, asset_key="server-1", name="Synthetic server", asset_type="server", importance=95, state="normal", configuration={}))
        db.commit()
        service = ResponseService()
        containment = next(item for item in service.ensure_recommendations(db, incident.id) if item.action == "isolate_virtual_node")
        try:
            service.execute(db, incident.id, containment.id, "analyst")
        except ResponseConflict:
            pass
        else:
            raise AssertionError("unapproved containment must not execute")
        service.decide(db, incident.id, containment.id, "analyst", True, "Reviewed synthetic event")
        result = service.execute(db, incident.id, containment.id, "analyst")
        assert result["status"] == "executed"
        assert db.scalar(select(VirtualAsset)).state == "simulated_contained"
        assert db.scalars(select(ResponseAuditLog)).all()


def test_closure_requires_reason_and_is_audited():
    with db_session() as db:
        incident = seed_incident(db, source="simulator")
        service = ResponseService()
        try:
            service.close(db, incident.id, "analyst", "")
        except ResponseConflict:
            pass
        else:
            raise AssertionError("closure reason must be required")
        service.close(db, incident.id, "analyst", "Investigation completed")
        assert db.get(IncidentRecord, incident.id).status == "closed"
        assert db.scalar(select(ResponseAuditLog)).action == "incident_closed"
