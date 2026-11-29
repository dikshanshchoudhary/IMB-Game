from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.models.events import AlertRecord, EventRecord, IncidentRecord, PredictionRecord, RiskAssessment
from app.schemas.events import EventIngestRequest, EventType
from app.services.events import EventProcessingService
from app.services.risk import RiskScorer
from imb.ml.model_registry import ModelRegistryError


class FakeRegistry:
    def __init__(self, active=True):
        self.active = active

    def active_model(self):
        return {"model_id": "sentinel/v1/test", "model_version": "v1"} if self.active else None

    def predict_with_probabilities(self, model_id, features):
        return (["attack"], {"benign": 0.1, "attack": 0.9})


def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[EventRecord.__table__, PredictionRecord.__table__, AlertRecord.__table__, RiskAssessment.__table__, IncidentRecord.__table__])
    return Session(engine)


def payload(severity=80):
    return EventIngestRequest(event_type=EventType.suspicious_connection, source="simulator", asset_id="asset-1", severity=severity, asset_importance=90, features={"bytes": 100}, context={"contextual_risk": 0.4})


def test_risk_scorer_is_transparent_and_not_calibrated():
    result = RiskScorer().score(predicted_class="attack", probabilities={"attack": 0.9}, confidence=0.9, severity=80, asset_importance=90, frequency=3, contextual_risk=0.2)
    assert result["score"] > 0
    assert result["factors"]["is_calibrated_probability"] is False
    assert result["factors"]["explanations"]


def test_event_processing_creates_risk_alert_and_incident():
    with db_session() as db:
        result = EventProcessingService(FakeRegistry()).process(payload(), db)
        assert result["predicted_class"] == "attack"
        assert result["risk"]["band"] in {"medium", "high", "critical"}
        assert result["alert"] is not None
        assert db.scalar(select(EventRecord)) is not None
        assert db.scalar(select(RiskAssessment)) is not None
        assert db.scalar(select(AlertRecord)) is not None
        assert db.scalar(select(IncidentRecord)).event_count == 1


def test_event_correlation_increments_incident():
    with db_session() as db:
        service = EventProcessingService(FakeRegistry())
        service.process(payload(), db)
        result = service.process(payload(), db)
        assert result["incident"]["event_count"] == 2
        assert len(db.scalars(select(IncidentRecord)).all()) == 1


def test_event_is_stored_but_fails_closed_without_model():
    with db_session() as db:
        try:
            EventProcessingService(FakeRegistry(active=False)).process(payload(), db)
        except ModelRegistryError:
            assert db.scalar(select(EventRecord)).status == "prediction_unavailable"
        else:
            raise AssertionError("event processing should fail without an active model")
