"""Artifact-backed Sentinel inference service."""

from __future__ import annotations

import hashlib
import json
import logging
from time import perf_counter
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.models.detection import DetectionRecord
from imb.ml.model_registry import ModelRegistry, ModelRegistryError

logger = logging.getLogger(__name__)


class DetectionService:
    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def health(self) -> dict[str, Any]:
        active = self.registry.active_model()
        if not active:
            return {"status": "unavailable", "model_available": False, "detail": "No active validated Sentinel model"}
        try:
            self.registry.load(active["model_id"])
        except Exception as exc:
            logger.exception("Sentinel model health check failed")
            return {"status": "unavailable", "model_available": False, "model_id": active["model_id"], "detail": str(exc)}
        return {"status": "ready", "model_available": True, "model_id": active["model_id"], "model_version": active["model_version"], "algorithm": active["algorithm"]}

    def predict(self, features: dict[str, Any], db: Session) -> dict[str, Any]:
        active = self.registry.active_model()
        if not active:
            raise ModelRegistryError("Inference unavailable: no active validated Sentinel model")
        started = perf_counter()
        predictions, probabilities = self.registry.predict_with_probabilities(active["model_id"], features)
        processing_ms = (perf_counter() - started) * 1000
        predicted_class = str(predictions[0])
        confidence = max(probabilities.values()) if probabilities else None
        indicators = [f"model_class:{predicted_class}"]
        if confidence is not None:
            indicators.append("probability_available")
            if confidence >= 0.8:
                indicators.append("high_model_confidence")
        feature_hash = hashlib.sha256(json.dumps(features, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        db.add(DetectionRecord(model_id=active["model_id"], predicted_class=predicted_class, probabilities=probabilities, risk_indicators=indicators, feature_hash=feature_hash, processing_ms=processing_ms))
        db.commit()
        logger.info("Sentinel prediction completed model_id=%s class=%s processing_ms=%.2f", active["model_id"], predicted_class, processing_ms)
        return {"predicted_class": predicted_class, "class_probabilities": probabilities, "confidence": confidence, "model_id": active["model_id"], "model_version": active["model_version"], "processing_time_ms": round(processing_ms, 3), "risk_indicators": indicators, "decision_support_disclaimer": "This prediction is decision support, not a guaranteed threat verdict."}

    @staticmethod
    def history(db: Session, offset: int, limit: int) -> list[dict[str, Any]]:
        rows = db.scalars(select(DetectionRecord).order_by(desc(DetectionRecord.created_at)).offset(offset).limit(limit)).all()
        return [{"id": row.id, "model_id": row.model_id, "predicted_class": row.predicted_class, "class_probabilities": row.probabilities, "risk_indicators": row.risk_indicators, "processing_time_ms": row.processing_ms, "created_at": row.created_at} for row in rows]
