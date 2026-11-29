"""Transparent, non-calibrated risk scoring for simulated event triage."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RiskWeights:
    model_signal: float = 0.30
    severity: float = 0.20
    asset_importance: float = 0.15
    frequency: float = 0.15
    confidence: float = 0.10
    contextual: float = 0.10


class RiskScorer:
    methodology_version = "heuristic-v1"

    def __init__(self, weights: RiskWeights | None = None) -> None:
        self.weights = weights or RiskWeights()
        if abs(sum(vars(self.weights).values()) - 1.0) > 1e-6:
            raise ValueError("Risk weights must sum to 1")

    def score(self, *, predicted_class: str, probabilities: dict[str, float] | None, confidence: float | None, severity: int, asset_importance: int, frequency: int, contextual_risk: float = 0.0) -> dict[str, Any]:
        probabilities = probabilities or {}
        model_signal = max((value for label, value in probabilities.items() if label.lower() in {"attack", "malicious", "suspicious"}), default=1.0 if predicted_class.lower() in {"attack", "malicious", "suspicious"} else 0.0)
        confidence_value = max(0.0, min(1.0, confidence if confidence is not None else 0.0))
        values = {"model_signal": model_signal, "severity": severity / 100, "asset_importance": asset_importance / 100, "frequency": min(frequency / 10, 1.0), "confidence": confidence_value, "uncertainty": 1.0 - confidence_value, "contextual": max(0.0, min(1.0, contextual_risk))}
        weighted = (values["model_signal"] * self.weights.model_signal + values["severity"] * self.weights.severity + values["asset_importance"] * self.weights.asset_importance + values["frequency"] * self.weights.frequency + values["confidence"] * self.weights.confidence + values["contextual"] * self.weights.contextual) * 100
        score = round(max(0.0, min(100.0, weighted)), 2)
        band = "critical" if score >= 85 else "high" if score >= 65 else "medium" if score >= 40 else "low"
        explanations = [f"model signal contributed {values['model_signal']:.2f}", f"event severity contributed {values['severity']:.2f}", f"asset importance contributed {values['asset_importance']:.2f}", f"{frequency} correlated events in the frequency window", f"confidence={confidence_value:.2f}; uncertainty={values['uncertainty']:.2f}"]
        return {"score": score, "band": band, "factors": {"values": values, "weights": vars(self.weights), "explanations": explanations, "is_calibrated_probability": False, "methodology_version": self.methodology_version}}


def alert_priority(score: float, severity: int) -> str | None:
    if score >= 85 or severity >= 90:
        return "critical"
    if score >= 65 or severity >= 75:
        return "high"
    if score >= 40:
        return "medium"
    return None
