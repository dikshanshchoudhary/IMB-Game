from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import secrets

from fastapi import Header, HTTPException, Request

from app.core.config import get_settings


def require_inference_key(x_imb_api_key: str | None = Header(default=None)) -> None:
    expected = get_settings().inference_api_key
    if not x_imb_api_key or not secrets.compare_digest(x_imb_api_key, expected):
        raise HTTPException(status_code=401, detail="A valid X-IMB-API-Key is required")


class InferenceRateLimiter:
    def __init__(self) -> None:
        self._requests: dict[str, deque[datetime]] = defaultdict(deque)

    def check(self, request: Request) -> None:
        now = datetime.now(timezone.utc)
        window_start = now - timedelta(minutes=1)
        key = request.client.host if request.client else "unknown"
        entries = self._requests[key]
        while entries and entries[0] < window_start:
            entries.popleft()
        if len(entries) >= get_settings().inference_rate_limit_per_minute:
            raise HTTPException(status_code=429, detail="Inference rate limit exceeded")
        entries.append(now)


inference_rate_limiter = InferenceRateLimiter()
