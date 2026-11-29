from fastapi import APIRouter

from app.api.v1.routes.system import router as system_router
from app.api.v1.routes.models import router as models_router
from app.api.v1.routes.detection import router as detection_router
from app.api.v1.routes.events import router as events_router

api_router = APIRouter()
api_router.include_router(system_router, tags=["system"])
api_router.include_router(models_router, tags=["models"])
api_router.include_router(detection_router, tags=["detection"])
api_router.include_router(events_router, tags=["events"])
