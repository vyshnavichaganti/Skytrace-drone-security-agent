"""Environment-driven application configuration for SKYTRACE."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Application
    env: str = Field(default="development", alias="SKYTRACE_ENV")
    log_level: str = Field(default="INFO", alias="SKYTRACE_LOG_LEVEL")

    # Storage paths
    db_path: Path = Field(default=Path("data/skytrace.db"), alias="SKYTRACE_DB_PATH")
    demo_db_path: Path = Field(default=Path("data/demo_skytrace.db"), alias="SKYTRACE_DEMO_DB_PATH")
    videos_dir: Path = Field(default=Path("data/videos"), alias="SKYTRACE_VIDEOS_DIR")
    simulated_dir: Path = Field(default=Path("data/simulated"), alias="SKYTRACE_SIMULATED_DIR")
    artifacts_dir: Path = Field(default=Path("data/artifacts"), alias="SKYTRACE_ARTIFACTS_DIR")
    zones_config_path: Path = Field(
        default=Path("backend/config/zones.yaml"), alias="SKYTRACE_ZONES_CONFIG"
    )
    rules_config_path: Path = Field(
        default=Path("backend/config/rules.yaml"), alias="SKYTRACE_RULES_CONFIG"
    )

    # Perception & correlation thresholds
    target_fps: float = Field(default=2.0, gt=0.0, alias="SKYTRACE_TARGET_FPS")
    det_conf_threshold: float = Field(default=0.45, ge=0.0, le=1.0, alias="SKYTRACE_DET_CONF_THRESHOLD")
    low_conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0, alias="SKYTRACE_LOW_CONF_THRESHOLD")
    yolo_weights: str = Field(default="yolov8n.pt", alias="SKYTRACE_YOLO_WEIGHTS")
    yolo_device: str = Field(default="cpu", alias="SKYTRACE_YOLO_DEVICE")
    yolo_tracker_config: str = Field(default="bytetrack.yaml", alias="SKYTRACE_YOLO_TRACKER")
    vlm_max_keyframes: int = Field(default=6, ge=1, alias="SKYTRACE_VLM_MAX_KEYFRAMES")
    loiter_threshold_sec: float = Field(default=15.0, ge=0.0, alias="SKYTRACE_LOITER_THRESHOLD_SEC")
    alert_cooldown_sec: float = Field(default=60.0, ge=0.0, alias="SKYTRACE_ALERT_COOLDOWN_SEC")
    telemetry_exact_match_tolerance_sec: float = Field(
        default=0.5, ge=0.0, alias="SKYTRACE_TELEMETRY_EXACT_TOLERANCE_SEC"
    )
    max_telemetry_sync_delta_sec: float = Field(
        default=2.0, ge=0.0, alias="SKYTRACE_MAX_TELEMETRY_SYNC_DELTA_SEC"
    )
    stale_telemetry_sync_delta_sec: Optional[float] = Field(
        default=None, ge=0.0, alias="SKYTRACE_STALE_TELEMETRY_SYNC_DELTA_SEC"
    )

    # Modular AI provider configuration (never hardcoded)
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    gemini_vlm_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_VLM_MODEL")
    gemini_llm_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_LLM_MODEL")
    vlm_timeout_sec: float = Field(default=10.0, gt=0.0, alias="SKYTRACE_VLM_TIMEOUT_SEC")

    # Server
    api_host: str = Field(default="127.0.0.1", alias="SKYTRACE_API_HOST")
    api_port: int = Field(default=8000, ge=1, le=65535, alias="SKYTRACE_API_PORT")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="SKYTRACE_CORS_ORIGINS",
    )

    @field_validator(
        "db_path",
        "demo_db_path",
        "videos_dir",
        "simulated_dir",
        "artifacts_dir",
        "zones_config_path",
        "rules_config_path",
        mode="before",
    )
    @classmethod
    def _resolve_project_relative_path(cls, value: str | Path) -> Path:
        path = Path(value)
        if not path.is_absolute():
            return (PROJECT_ROOT / path).resolve()
        return path

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _normalize_empty_key(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key)

    def ensure_directories(self) -> None:
        """Create managed runtime directories without altering source media folders."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.simulated_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
