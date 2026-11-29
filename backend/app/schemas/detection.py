from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DetectionRequest(BaseModel):
    features: dict[str, Any] = Field(min_length=1, max_length=500)


class DetectionResponse(BaseModel):
    predicted_class: str
    class_probabilities: dict[str, float] | None
    confidence: float | None
    model_id: str
    model_version: str
    processing_time_ms: float
    risk_indicators: list[str]
    decision_support_disclaimer: str


class DetectionHistoryItem(BaseModel):
    id: int
    model_id: str
    predicted_class: str
    class_probabilities: dict[str, float] | None
    risk_indicators: list[str]
    processing_time_ms: float
    created_at: datetime
