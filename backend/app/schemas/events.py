from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EventType(str, Enum):
    normal_network = "normal_network"
    suspicious_connection = "suspicious_connection"
    unusual_traffic_volume = "unusual_traffic_volume"
    authentication_anomaly = "authentication_anomaly"
    policy_violation = "policy_violation"
    dataset_derived = "dataset_derived"


class EventIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_type: EventType
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: str = Field(min_length=1, max_length=255)
    asset_id: str = Field(min_length=1, max_length=255)
    severity: int = Field(default=50, ge=0, le=100)
    asset_importance: int = Field(default=50, ge=0, le=100)
    features: dict[str, Any] = Field(min_length=1, max_length=500)
    context: dict[str, Any] = Field(default_factory=dict, max_length=50)

class RiskResponse(BaseModel):
    score: float
    band: str
    factors: dict[str, Any]


class EventProcessResponse(BaseModel):
    event_id: int
    event_type: str
    predicted_class: str
    class_probabilities: dict[str, float] | None
    confidence: float | None
    risk: RiskResponse
    alert: dict[str, Any] | None
    incident: dict[str, Any]
    model_version: str
    decision_support_disclaimer: str


class EventHistoryItem(BaseModel):
    event_id: int
    event_type: str
    source: str
    asset_id: str
    severity: int
    status: str
    risk_score: float | None
    risk_band: str | None
    alert_priority: str | None
    occurred_at: datetime
