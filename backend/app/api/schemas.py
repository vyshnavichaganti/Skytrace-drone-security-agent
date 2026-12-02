"""FastAPI request and response schemas for SKYTRACE."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from backend.app.agents.state import AnalystResponse, ConversationTurn, RecommendedAction
from backend.app.schemas import (
    Alert,
    AlertIncidentStatus,
    AlertIncidentWorkflow,
    EntityAppearance,
    EntityProfile,
    EventDNA,
    Frame,
    PatrolRun,
    PatrolTrackSummary,
    ReviewStatus,
    SecurityEvent,
    TelemetryQuality,
    TelemetrySample,
    UnifiedObservation,
)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database_ok: bool
    fts5_ok: bool
    llm_configured: bool
    analyst_mode: Literal["gemini_llm", "deterministic_fallback"]
    available_scenarios_count: int


class ScenarioInfo(BaseModel):
    scenario_name: str
    scenario_id: str
    title: str
    category: str
    description: str
    frame_count: int
    group: Literal["canonical", "evaluation"] = "evaluation"


class DashboardSummaryResponse(BaseModel):
    total_patrols: int
    total_frames: int
    total_observations: int
    total_events: int
    total_alerts: int
    total_suppressed_alerts: int = 0
    severity_breakdown: dict[str, int]
    recent_alerts: list[Alert]
    recent_patrols: list[PatrolRun]
    available_scenarios: list[ScenarioInfo]
    patrol_latest_telemetry: dict[str, TelemetrySample] = Field(default_factory=dict)
    patrol_latest_telemetry_quality: dict[str, TelemetryQuality] = Field(default_factory=dict)
    alert_incident_times: dict[str, dict[str, Any]] = Field(default_factory=dict)
    patrol_summaries_brief: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PatrolFrameItem(BaseModel):
    frame: Frame
    observation_count: int
    descriptions: list[str] = Field(default_factory=list)
    zone_ids: list[str] = Field(default_factory=list)
    object_labels: list[str] = Field(default_factory=list)
    frame_image_url: Optional[str] = None
    telemetry: Optional[TelemetrySample] = None
    event_ids: list[str] = Field(default_factory=list)
    alert_ids: list[str] = Field(default_factory=list)


class PatrolDetailResponse(BaseModel):
    run: PatrolRun
    frames_count: int
    observations_count: int
    events_count: int
    alerts_count: int
    suppressed_alerts_count: int = 0
    severity_breakdown: dict[str, int] = Field(
        default_factory=lambda: {"critical": 0, "high": 0, "medium": 0, "low": 0}
    )
    one_sentence_summary: str
    tracks: list[PatrolTrackSummary] = Field(default_factory=list)


class EventDetailResponse(BaseModel):
    event: SecurityEvent
    observations: list[UnifiedObservation]
    alerts: list[Alert]
    alert_incident_workflows: dict[str, AlertIncidentWorkflow] = Field(default_factory=dict)
    entities: list[EntityProfile] = Field(default_factory=list)
    recommended_actions: list[RecommendedAction] = Field(default_factory=list)


class EventReviewRequest(BaseModel):
    new_status: ReviewStatus
    reviewer: str = Field(min_length=1, max_length=120)
    notes: str = Field(default="", max_length=2000)


class AlertIncidentTransitionRequest(BaseModel):
    new_status: AlertIncidentStatus
    investigation_note: str = Field(default="", max_length=2000)


class EntityHistoryResponse(BaseModel):
    entity: EntityProfile
    appearances: list[EntityAppearance]
    observations: list[UnifiedObservation]
    is_identity_verified: Literal[False] = False
    uncertainty_disclaimer: str


class AnalystAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1500)
    run_id: Optional[str] = None
    conversation_history: list[ConversationTurn] = Field(default_factory=list)


class AnalystSummaryRequest(BaseModel):
    run_id: str = Field(min_length=1)


class ScenarioRunRequest(BaseModel):
    run_id: Optional[str] = Field(default=None, min_length=1, max_length=100)


class ScenarioRunResponse(BaseModel):
    scenario_name: str
    run: PatrolRun
    frames_count: int
    observations_count: int
    events_count: int
    alerts_created_count: int
    suppressed_alerts_count: int
    events: list[SecurityEvent]
    alerts: list[Alert]
    executed_at: datetime
