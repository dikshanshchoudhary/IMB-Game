from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class NoteCreate(BaseModel):
    author: str = Field(min_length=1, max_length=120)
    body: str = Field(min_length=1, max_length=5000)


class DecisionRequest(BaseModel):
    actor: str = Field(min_length=1, max_length=120)
    reason: str = Field(default="", max_length=2000)


class IncidentSummary(BaseModel):
    id: int
    incident_key: str
    priority: str
    status: str
    event_count: int
    summary: str
    last_seen: datetime


class RecommendationView(BaseModel):
    id: int
    action: str
    title: str
    rationale: str
    priority: str
    status: str
    requires_human_approval: bool
    context: dict[str, Any]

