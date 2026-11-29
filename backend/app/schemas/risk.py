from pydantic import BaseModel


class RiskMethodologyResponse(BaseModel):
    methodology_version: str
    weights: dict[str, float]
    calibrated_probability_warning: str
