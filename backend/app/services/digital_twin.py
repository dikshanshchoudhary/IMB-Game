"""Isolated NetworkX digital-twin orchestration for synthetic scenarios."""

from __future__ import annotations

import random
from datetime import datetime, timezone
from typing import Any

import networkx as nx
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.digital_twin import SimulationRun, TwinScenario, TwinTopology, VirtualAsset, VirtualConnection
from app.schemas.digital_twin import AssetCreate, ConnectionCreate, ScenarioCreate, TopologyCreate
from app.schemas.events import EventIngestRequest, EventType
from app.services.events import EventProcessingService


class DigitalTwinNotFound(LookupError):
    pass


class DigitalTwinConflict(ValueError):
    pass


class DigitalTwinService:
    """Manage virtual graph state; no sockets, subprocesses, or real network calls."""

    def __init__(self, registry: Any) -> None:
        self.registry = registry

    @staticmethod
    def _topology(db: Session, topology_id: int) -> TwinTopology:
        topology = db.get(TwinTopology, topology_id)
        if not topology:
            raise DigitalTwinNotFound("Topology not found")
        return topology

    @staticmethod
    def _graph(db: Session, topology_id: int) -> nx.DiGraph:
        graph = nx.DiGraph()
        assets = db.scalars(select(VirtualAsset).where(VirtualAsset.topology_id == topology_id)).all()
        for asset in assets:
            graph.add_node(asset.id, asset=asset)
        connections = db.scalars(select(VirtualConnection).where(VirtualConnection.topology_id == topology_id)).all()
        for connection in connections:
            graph.add_edge(connection.source_asset_id, connection.target_asset_id, connection=connection)
        return graph

    def create_topology(self, db: Session, payload: TopologyCreate) -> TwinTopology:
        topology = TwinTopology(name=payload.name, description=payload.description)
        db.add(topology)
        db.commit()
        db.refresh(topology)
        return topology

    def add_asset(self, db: Session, topology_id: int, payload: AssetCreate) -> VirtualAsset:
        self._topology(db, topology_id)
        duplicate = db.scalar(select(VirtualAsset).where(VirtualAsset.topology_id == topology_id, VirtualAsset.asset_key == payload.asset_key))
        if duplicate:
            raise DigitalTwinConflict("Asset key already exists in this topology")
        asset = VirtualAsset(topology_id=topology_id, asset_key=payload.asset_key, name=payload.name, asset_type=payload.asset_type.value, importance=payload.importance, configuration=payload.configuration)
        db.add(asset)
        db.commit()
        db.refresh(asset)
        return asset

    def add_connection(self, db: Session, topology_id: int, payload: ConnectionCreate) -> VirtualConnection:
        self._topology(db, topology_id)
        source = db.get(VirtualAsset, payload.source_asset_id)
        target = db.get(VirtualAsset, payload.target_asset_id)
        if not source or not target or source.topology_id != topology_id or target.topology_id != topology_id:
            raise DigitalTwinConflict("Both connection endpoints must belong to the topology")
        if source.id == target.id:
            raise DigitalTwinConflict("Self-connections are not supported")
        connection = VirtualConnection(topology_id=topology_id, source_asset_id=source.id, target_asset_id=target.id, channel=payload.channel, policy=payload.policy, capacity=payload.capacity)
        db.add(connection)
        db.commit()
        db.refresh(connection)
        return connection

    def topology_view(self, db: Session, topology_id: int) -> dict[str, Any]:
        topology = self._topology(db, topology_id)
        graph = self._graph(db, topology_id)
        positions = nx.circular_layout(graph, scale=1.0) if graph.nodes else {}
        assets = []
        for asset in db.scalars(select(VirtualAsset).where(VirtualAsset.topology_id == topology_id).order_by(VirtualAsset.id)).all():
            point = positions.get(asset.id, [0.0, 0.0])
            assets.append({"id": asset.id, "asset_key": asset.asset_key, "name": asset.name, "asset_type": asset.asset_type, "importance": asset.importance, "state": asset.state, "configuration": asset.configuration, "x": round(float(point[0]), 5), "y": round(float(point[1]), 5)})
        connections = [{"id": c.id, "source_asset_id": c.source_asset_id, "target_asset_id": c.target_asset_id, "channel": c.channel, "policy": c.policy, "capacity": c.capacity} for c in db.scalars(select(VirtualConnection).where(VirtualConnection.topology_id == topology_id).order_by(VirtualConnection.id)).all()]
        return {"id": topology.id, "name": topology.name, "description": topology.description, "assets": assets, "connections": connections}

    def create_scenario(self, db: Session, topology_id: int, payload: ScenarioCreate) -> TwinScenario:
        self._topology(db, topology_id)
        scenario = TwinScenario(topology_id=topology_id, name=payload.name, seed=payload.seed, specification=payload.specification)
        db.add(scenario)
        db.commit()
        db.refresh(scenario)
        return scenario

    def run_scenario(self, db: Session, scenario_id: int, steps: int) -> dict[str, Any]:
        scenario = db.get(TwinScenario, scenario_id)
        if not scenario:
            raise DigitalTwinNotFound("Scenario not found")
        topology = self._topology(db, scenario.topology_id)
        assets = db.scalars(select(VirtualAsset).where(VirtualAsset.topology_id == topology.id)).all()
        by_key = {a.asset_key: a for a in assets}
        spec = scenario.specification or {}
        templates = spec.get("events", [])
        if not templates:
            templates = [{"event_type": "normal_network", "asset_id": assets[0].asset_key if assets else "virtual-asset", "severity": 10, "features": {"synthetic_event": 1}}]
        state = {"asset_states": {a.asset_key: a.state for a in assets}, "resource_budget": spec.get("resource_budget", 100), "monitoring": spec.get("monitoring", [])}
        run = SimulationRun(scenario_id=scenario.id, status="running", seed=scenario.seed, state=state, generated_event_ids=[])
        db.add(run)
        db.commit()
        processor = EventProcessingService(self.registry)
        results: list[dict[str, Any]] = []
        event_ids: list[int] = []
        rng = random.Random(scenario.seed)
        for step in range(steps):
            template = templates[step % len(templates)]
            event_type = EventType(template.get("event_type", "dataset_derived"))
            asset_key = template.get("asset_id") or template.get("target_asset_key") or (assets[0].asset_key if assets else "virtual-asset")
            asset = by_key.get(asset_key)
            payload = EventIngestRequest(event_type=event_type, source=f"digital-twin:{topology.name}", asset_id=asset_key, severity=int(template.get("severity", 50)), asset_importance=asset.importance if asset else 50, features=dict(template.get("features", {"synthetic_event": 1})), context={**dict(template.get("context", {})), "simulation_step": step + 1, "simulation_seed": scenario.seed})
            result = processor.process(payload, db)
            results.append(result)
            event_ids.append(result["event_id"])
            state["resource_budget"] = max(0, int(state["resource_budget"]) - int(template.get("resource_cost", 1)))
            if template.get("contain") or asset_key in spec.get("containment", {}).get("asset_keys", []):
                contained = by_key.get(asset_key)
                if contained:
                    contained.state = "simulated_contained"
                    state["asset_states"][asset_key] = contained.state
            state["last_event_type"] = event_type.value
            state["last_step"] = step + 1
            state["random_marker"] = rng.randint(0, 1000000)
        run.status = "completed"
        run.step_count = steps
        run.state = state
        run.generated_event_ids = event_ids
        run.finished_at = datetime.now(timezone.utc)
        db.commit()
        return {"run_id": run.id, "status": run.status, "steps": steps, "state": state, "generated_event_ids": event_ids, "event_results": results, "isolation_notice": "Simulation is isolated and synthetic. No real network action was taken."}

    @staticmethod
    def history(db: Session, topology_id: int | None = None) -> list[dict[str, Any]]:
        stmt = select(SimulationRun).join(TwinScenario).order_by(SimulationRun.id.desc())
        if topology_id is not None:
            stmt = stmt.where(TwinScenario.topology_id == topology_id)
        return [{"run_id": r.id, "scenario_id": r.scenario_id, "status": r.status, "steps": r.step_count, "seed": r.seed, "generated_event_ids": r.generated_event_ids, "started_at": r.started_at, "finished_at": r.finished_at} for r in db.scalars(stmt).all()]
