from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, JSON, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class TwinTopology(Base):
    __tablename__ = "twin_topologies"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160), unique=True, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class VirtualAsset(Base):
    __tablename__ = "virtual_assets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    topology_id: Mapped[int] = mapped_column(ForeignKey("twin_topologies.id"), index=True)
    asset_key: Mapped[str] = mapped_column(String(120), index=True)
    name: Mapped[str] = mapped_column(String(160))
    asset_type: Mapped[str] = mapped_column(String(40))
    importance: Mapped[int] = mapped_column(Integer, default=50)
    state: Mapped[str] = mapped_column(String(40), default="normal")
    configuration: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class VirtualConnection(Base):
    __tablename__ = "virtual_connections"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    topology_id: Mapped[int] = mapped_column(ForeignKey("twin_topologies.id"), index=True)
    source_asset_id: Mapped[int] = mapped_column(ForeignKey("virtual_assets.id"))
    target_asset_id: Mapped[int] = mapped_column(ForeignKey("virtual_assets.id"))
    channel: Mapped[str] = mapped_column(String(80), default="abstract")
    policy: Mapped[str] = mapped_column(String(30), default="allowed")
    capacity: Mapped[int] = mapped_column(Integer, default=100)


class TwinScenario(Base):
    __tablename__ = "twin_scenarios"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    topology_id: Mapped[int] = mapped_column(ForeignKey("twin_topologies.id"), index=True)
    name: Mapped[str] = mapped_column(String(160))
    specification: Mapped[dict[str, Any]] = mapped_column(JSON)
    seed: Mapped[int] = mapped_column(Integer, default=42)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SimulationRun(Base):
    __tablename__ = "simulation_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scenario_id: Mapped[int] = mapped_column(ForeignKey("twin_scenarios.id"), index=True)
    status: Mapped[str] = mapped_column(String(40), default="created")
    seed: Mapped[int] = mapped_column(Integer)
    step_count: Mapped[int] = mapped_column(Integer, default=0)
    state: Mapped[dict[str, Any]] = mapped_column(JSON)
    generated_event_ids: Mapped[list[int]] = mapped_column(JSON, default=list)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
