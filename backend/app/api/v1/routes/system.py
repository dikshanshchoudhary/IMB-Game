from fastapi import APIRouter

from app.core.config import get_settings
from app.schemas.system import HealthResponse, PlatformStatus

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(status="ok", service=settings.app_name, version=settings.app_version)


@router.get("/status", response_model=PlatformStatus)
def platform_status() -> PlatformStatus:
    settings = get_settings()
    return PlatformStatus(environment=settings.environment, simulator="available", ai_services="not_configured", database="configured")
