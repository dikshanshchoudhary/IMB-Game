from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.models.detection import DetectionRecord
from app.services.detection import DetectionService
from imb.ml.model_registry import ModelRegistryError


class FakeRegistry:
    def __init__(self, active=True):
        self.active = active

    def active_model(self):
        return {"model_id": "sentinel/v1/random_forest", "model_version": "v1", "algorithm": "random_forest"} if self.active else None

    def predict_with_probabilities(self, model_id, features):
        assert model_id == "sentinel/v1/random_forest"
        assert features == {"bytes": 10}
        return (["benign"], {"benign": 0.9, "attack": 0.1})

    def load(self, model_id):
        return object()


def test_prediction_is_stored_and_returns_probabilities():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[DetectionRecord.__table__])
    with Session(engine) as db:
        result = DetectionService(FakeRegistry()).predict({"bytes": 10}, db)
        stored = db.scalars(select(DetectionRecord)).one()
    assert result["predicted_class"] == "benign"
    assert result["class_probabilities"]["attack"] == 0.1
    assert stored.feature_hash


def test_prediction_without_active_model_fails_closed():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[DetectionRecord.__table__])
    with Session(engine) as db:
        try:
            DetectionService(FakeRegistry(active=False)).predict({"bytes": 10}, db)
        except ModelRegistryError as exc:
            assert "no active" in str(exc).lower()
        else:
            raise AssertionError("prediction should fail when no active model exists")
