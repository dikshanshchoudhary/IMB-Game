from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.db.base import Base
from app.models.digital_twin import SimulationRun, TwinScenario, TwinTopology, VirtualAsset, VirtualConnection
from app.models.events import AlertRecord, EventRecord, IncidentRecord, PredictionRecord, RiskAssessment
from app.schemas.digital_twin import AssetCreate, AssetType, ConnectionCreate, ScenarioCreate, TopologyCreate
from app.services.digital_twin import DigitalTwinService
from imb.ml.model_registry import ModelRegistryError


class FakeRegistry:
    def __init__(self, active=True):
        self.active = active

    def active_model(self):
        return {"model_id": "sentinel/v1/test", "model_version": "v1"} if self.active else None

    def predict_with_probabilities(self, model_id, features):
        return (["attack"], {"benign": 0.2, "attack": 0.8})


def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[TwinTopology.__table__, VirtualAsset.__table__, VirtualConnection.__table__, TwinScenario.__table__, SimulationRun.__table__, EventRecord.__table__, PredictionRecord.__table__, AlertRecord.__table__, RiskAssessment.__table__, IncidentRecord.__table__])
    return Session(engine)


def setup_twin(db):
    service = DigitalTwinService(FakeRegistry())
    topology = service.create_topology(db, TopologyCreate(name="test-twin", description="synthetic"))
    workstation = service.add_asset(db, topology.id, AssetCreate(asset_key="workstation-1", name="Workstation", asset_type=AssetType.workstation))
    server = service.add_asset(db, topology.id, AssetCreate(asset_key="server-1", name="Server", asset_type=AssetType.server, importance=90))
    service.add_connection(db, topology.id, ConnectionCreate(source_asset_id=workstation.id, target_asset_id=server.id))
    return service, topology, workstation, server


def test_topology_view_contains_networkx_layout_and_edges():
    with db_session() as db:
        service, topology, _, _ = setup_twin(db)
        view = service.topology_view(db, topology.id)
        assert len(view["assets"]) == 2
        assert view["assets"][0]["x"] != view["assets"][1]["x"]
        assert len(view["connections"]) == 1


def test_scenario_generates_event_through_event_engine_and_containment_is_virtual():
    with db_session() as db:
        service, topology, _, server = setup_twin(db)
        scenario = service.create_scenario(db, topology.id, ScenarioCreate(name="containment", seed=7, specification={"events": [{"event_type": "suspicious_connection", "asset_id": "server-1", "severity": 80, "features": {"bytes": 100}, "contain": True}]}))
        result = service.run_scenario(db, scenario.id, 2)
        assert result["status"] == "completed"
        assert len(result["generated_event_ids"]) == 2
        assert result["isolation_notice"].startswith("Simulation is isolated")
        assert db.get(VirtualAsset, server.id).state == "simulated_contained"
        assert db.scalar(select(EventRecord)).status == "processed"


def test_scenario_fails_closed_when_detection_model_is_unavailable():
    with db_session() as db:
        service, topology, _, _ = setup_twin(db)
        service.registry = FakeRegistry(active=False)
        scenario = service.create_scenario(db, topology.id, ScenarioCreate(name="no-model", specification={"events": [{"event_type": "normal_network", "asset_id": "workstation-1", "features": {"bytes": 1}}]}))
        try:
            service.run_scenario(db, scenario.id, 1)
        except ModelRegistryError:
            assert db.scalar(select(SimulationRun)).status == "running"
            assert db.scalar(select(EventRecord)).status == "prediction_unavailable"
        else:
            raise AssertionError("simulation should fail without an active model")
