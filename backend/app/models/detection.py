from datetime import datetime
from typing import Any

from sqlalchemy import DateTime, Integer, JSON, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class DetectionRecord(Base):
    __tablename__ = "detection_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[str] = mapped_column(String(255), index=True)
    predicted_class: Mapped[str] = mapped_column(String(120))
    probabilities: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    risk_indicators: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    feature_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    processing_ms: Mapped[float] = mapped_column(nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True, nullable=False)
