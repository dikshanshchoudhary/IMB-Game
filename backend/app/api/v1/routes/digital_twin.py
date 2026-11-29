from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.core.config import get_settings
from app.core.inference_security import require_inference_key
from app.models.digital_twin import TwinScenario, TwinTopology
from app.schemas.digital_twin import AssetCreate, ConnectionCreate, ScenarioCreate, SimulationRequest, TopologyCreate
from app.services.digital_twin import DigitalTwinConflict, DigitalTwinNotFound, DigitalTwinService
from imb.ml.model_registry import ModelRegistry, ModelRegistryError

router = APIRouter(prefix="/digital-twin", dependencies=[Depends(require_inference_key)])


def service() -> DigitalTwinService:
    return DigitalTwinService(ModelRegistry(get_settings().model_registry_path))


@router.post("/topologies")
def create_topology(payload: TopologyCreate, db: Session = Depends(get_db)):
    try:
        return service().topology_view(db, service().create_topology(db, payload).id)
    except Exception as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/topologies")
def list_topologies(db: Session = Depends(get_db)):
    return [{"id": t.id, "name": t.name, "description": t.description} for t in db.scalars(select(TwinTopology).order_by(TwinTopology.id)).all()]


@router.get("/topologies/{topology_id}")
def get_topology(topology_id: int, db: Session = Depends(get_db)):
    try:
        return service().topology_view(db, topology_id)
    except DigitalTwinNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/topologies/{topology_id}/assets")
def add_asset(topology_id: int, payload: AssetCreate, db: Session = Depends(get_db)):
    try:
        asset = service().add_asset(db, topology_id, payload)
        return {"id": asset.id, "asset_key": asset.asset_key, "name": asset.name, "asset_type": asset.asset_type, "state": asset.state}
    except DigitalTwinNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DigitalTwinConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/topologies/{topology_id}/connections")
def add_connection(topology_id: int, payload: ConnectionCreate, db: Session = Depends(get_db)):
    try:
        connection = service().add_connection(db, topology_id, payload)
        return {"id": connection.id, "source_asset_id": connection.source_asset_id, "target_asset_id": connection.target_asset_id, "policy": connection.policy}
    except DigitalTwinNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DigitalTwinConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/topologies/{topology_id}/scenarios")
def create_scenario(topology_id: int, payload: ScenarioCreate, db: Session = Depends(get_db)):
    try:
        scenario = service().create_scenario(db, topology_id, payload)
        return {"id": scenario.id, "topology_id": scenario.topology_id, "name": scenario.name, "seed": scenario.seed, "specification": scenario.specification}
    except DigitalTwinNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/scenarios/{scenario_id}/simulate")
def simulate(scenario_id: int, payload: SimulationRequest, db: Session = Depends(get_db)):
    try:
        return service().run_scenario(db, scenario_id, payload.steps)
    except DigitalTwinNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelRegistryError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/simulations")
def simulation_history(topology_id: int | None = None, db: Session = Depends(get_db)):
    return service().history(db, topology_id)
