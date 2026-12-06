"""Application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    postgres_host: str = "localhost"
    postgres_port: int = 5433
    postgres_db: str = "pdm"
    postgres_user: str = "pdm"
    postgres_password: str = "pdm_secret"
    database_url: str | None = None

    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic: str = "sensor.readings"
    kafka_group_id: str = "pdm-feature-consumers"
    kafka_dlq_topic: str = "sensor.readings.dlq"
    kafka_alerts_topic: str = "maintenance.alerts"
    kafka_partitions: int = 3

    model_path: str = "models/final_model.joblib"
    baseline_model_path: str = "models/baseline_model.joblib"
    failure_horizon: int = 7

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @property
    def sqlalchemy_url(self) -> str:
        if self.database_url:
            return self.database_url
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def redis_url(self) -> str:
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"

    def resolve_path(self, relative: str) -> Path:
        path = Path(relative)
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path


settings = Settings()
