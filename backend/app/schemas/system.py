from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


class PlatformStatus(BaseModel):
    environment: str
    simulator: str
    ai_services: str
    database: str
