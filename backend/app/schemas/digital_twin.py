from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AssetType(str, Enum):
    workstation = "workstation"
    server = "server"
    database = "database"
    gateway = "gateway"
    security_device = "security_device"
    critical_asset = "critical_asset"


class TopologyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=2000)


class AssetCreate(BaseModel):
    asset_key: str = Field(min_length=1, max_length=120)
    name: str = Field(min_length=1, max_length=160)
    asset_type: AssetType
    importance: int = Field(default=50, ge=0, le=100)
    configuration: dict[str, Any] = Field(default_factory=dict, max_length=50)


class ConnectionCreate(BaseModel):
    source_asset_id: int
    target_asset_id: int
    channel: str = Field(default="abstract", max_length=80)
    policy: str = Field(default="allowed", pattern="^(allowed|monitored|blocked)$")
    capacity: int = Field(default=100, ge=1, le=10000)


class ScenarioCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    seed: int = 42
    specification: dict[str, Any] = Field(description="Declarative simulated conditions and event templates")


class SimulationRequest(BaseModel):
    steps: int = Field(default=1, ge=1, le=100)


class TopologyView(BaseModel):
    id: int
    name: str
    description: str
    assets: list[dict[str, Any]]
    connections: list[dict[str, Any]]


class SimulationView(BaseModel):
    run_id: int
    status: str
    steps: int
    state: dict[str, Any]
    generated_event_ids: list[int]
    event_results: list[dict[str, Any]]
    isolation_notice: str
