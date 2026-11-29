"""Validated environment-backed application settings."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "IMB Security Platform"
    app_version: str = "0.1.0"
    environment: str = "development"
    log_level: str = "INFO"
    database_url: str = "postgresql+psycopg://imb:imb@localhost:5432/imb"
    secret_key: str = Field(default="development-only-change-me", min_length=16)
    access_token_expire_minutes: int = Field(default=30, ge=5, le=1440)
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    model_registry_path: str = str(Path(__file__).resolve().parents[3] / "models")
    inference_api_key: str = Field(default="development-only-inference-key", min_length=16)
    inference_max_payload_bytes: int = Field(default=65536, ge=1024, le=1048576)
    inference_rate_limit_per_minute: int = Field(default=60, ge=1, le=10000)

    model_config = SettingsConfigDict(env_file=".env", env_prefix="IMB_", extra="ignore")

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()

