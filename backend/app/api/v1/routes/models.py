from fastapi import APIRouter, HTTPException

from app.core.config import get_settings
from app.schemas.models import ModelActionResponse, PredictionRequest
from imb.ml.model_registry import ModelRegistry, ModelRegistryError

router = APIRouter(prefix="/models")


def registry() -> ModelRegistry:
    return ModelRegistry(get_settings().model_registry_path)


@router.get("")
def list_models() -> dict[str, object]:
    service = registry()
    return {"models": service.list_models(), "active_model": service.active_model(), "comparison": service.compare()}


@router.get("/compare")
def compare_models() -> dict[str, object]:
    return {"models": registry().compare()}


@router.post("/{model_id:path}/activate", response_model=ModelActionResponse)
def activate_model(model_id: str) -> dict[str, str]:
    try:
        record = registry().activate(model_id)
    except ModelRegistryError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"model_id": record["model_id"], "status": record["status"]}


@router.post("/{model_id:path}/predict")
def predict(model_id: str, request: PredictionRequest) -> dict[str, object]:
    try:
        return {"model_id": model_id, "predictions": registry().predict(model_id, request.features)}
    except ModelRegistryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
