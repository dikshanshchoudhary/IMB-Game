from typing import Any

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(min_length=1)


class ModelActionResponse(BaseModel):
    model_id: str
    status: str
