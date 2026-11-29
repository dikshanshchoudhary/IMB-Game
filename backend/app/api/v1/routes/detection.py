from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.inference_security import inference_rate_limiter, require_inference_key
from app.db.session import get_db
from app.schemas.detection import DetectionHistoryItem, DetectionRequest, DetectionResponse
from app.services.detection import DetectionService
from imb.ml.model_registry import ModelRegistry, ModelRegistryError

router = APIRouter(prefix="/detection", dependencies=[Depends(require_inference_key)])


def service() -> DetectionService:
    return DetectionService(ModelRegistry(get_settings().model_registry_path))


@router.post("/predict", response_model=DetectionResponse)
def predict(request: Request, payload: DetectionRequest, db: Session = Depends(get_db)) -> dict[str, object]:
    inference_rate_limiter.check(request)
    try:
        return service().predict(payload.features, db)
    except ModelRegistryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail="Inference service failed; no prediction was returned") from exc


@router.get("/models")
def models() -> dict[str, object]:
    registry = ModelRegistry(get_settings().model_registry_path)
    available = [item for item in registry.list_models("Sentinel") if item.get("status") in {"validated", "active"}]
    return {"models": available, "active_model": registry.active_model("Sentinel")}


@router.get("/history", response_model=list[DetectionHistoryItem])
def history(offset: int = Query(default=0, ge=0), limit: int = Query(default=25, ge=1, le=100), db: Session = Depends(get_db)) -> list[dict[str, object]]:
    return service().history(db, offset, limit)


@router.get("/health")
def health() -> dict[str, object]:
    return service().health()
