"""Pydantic v2 domain models and Event DNA schemas for SKYTRACE."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp compatible with Python 3.10+."""
    return datetime.now(timezone.utc)


VideoOrigin = Literal["observed_video", "synthetic_scenario", "synthetic_replay"]
TelemetryOrigin = Literal["simulated_telemetry", "ingested_log", "none"]
TelemetryQuality = Literal["matched", "interpolated", "stale", "missing"]
ConfidenceTier = Literal["high", "low_confidence_candidate"]
EvidenceQuality = Literal["high", "medium", "low", "degraded"]
ReviewStatus = Literal["unreviewed", "confirmed", "false_positive", "escalated", "needs_context"]
AlertSeverity = Literal["low", "medium", "high", "critical"]
AlertStatus = Literal["active", "suppressed", "acknowledged", "resolved"]
AlertIncidentStatus = Literal["ACTIVE", "ACKNOWLEDGED", "INVESTIGATING", "RESOLVED"]
RunStatus = Literal["pending", "running", "completed", "failed"]
RestrictionLevel = Literal["public", "monitored", "restricted"]
VLMStatus = Literal["ok", "fallback", "timeout", "error", "skipped"]
ObservationSourceType = Literal["visual", "text"]
EntityMatchKind = Literal[
    "confirmed_track_identity",
    "candidate_historical_match",
    "unverified_entity",
]


class SkytraceBaseModel(BaseModel):
    """Base model with strict validation defaults."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PatrolRun(SkytraceBaseModel):
    """Metadata and diagnostics for a single drone patrol ingestion/analysis run."""

    run_id: str = Field(min_length=1)
    video_path: str = Field(min_length=1)
    video_origin: VideoOrigin = "observed_video"
    telemetry_origin: TelemetryOrigin = "simulated_telemetry"
    fps_source: float = Field(gt=0.0)
    fps_analyzed: float = Field(gt=0.0)
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: Optional[datetime] = None
    status: RunStatus = "pending"
    pipeline_metrics: dict[str, Any] = Field(default_factory=dict)


class TelemetrySample(SkytraceBaseModel):
    """Single drone telemetry measurement with explicit data origin."""

    sample_id: Optional[int] = None
    run_id: str = Field(min_length=1)
    timestamp_sec: float = Field(ge=0.0)
    lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    local_x_m: Optional[float] = None
    local_y_m: Optional[float] = None
    alt_m: Optional[float] = Field(default=None, ge=-50.0, le=5000.0)
    heading_deg: Optional[float] = Field(default=None, ge=0.0, le=360.0)
    speed_mps: Optional[float] = Field(default=None, ge=0.0)
    battery_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    camera_zone_hint: Optional[str] = None
    data_origin: TelemetryOrigin = "simulated_telemetry"


class Frame(SkytraceBaseModel):
    """Indexed video frame aligned with optional telemetry."""

    frame_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    wall_ts_utc: Optional[datetime] = None
    telemetry_sample_id: Optional[int] = None
    telemetry_quality: TelemetryQuality = "missing"
    keyframe_path: Optional[str] = None
    width: Optional[int] = Field(default=None, gt=0)
    height: Optional[int] = Field(default=None, gt=0)


class Detection(SkytraceBaseModel):
    """Object detection observation on a single frame using normalized [0..1] bbox."""

    detection_id: str = Field(min_length=1)
    frame_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    tracker_id: Optional[int] = Field(default=None, ge=0)
    class_name: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_tier: ConfidenceTier = "high"
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)
    zone_id: Optional[str] = None
    descriptor: Optional[list[float]] = None

    @model_validator(mode="after")
    def _validate_bbox(self) -> Detection:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Bounding box must satisfy x1 < x2 and y1 < y2")
        return self


class ObjectTrack(SkytraceBaseModel):
    """Intra-clip object trajectory tracked strictly within a single PatrolRun."""

    id: Optional[int] = None
    run_id: str = Field(min_length=1)
    tracker_id: int = Field(ge=0)
    identity_scope: Literal["intra_clip_tracker"] = "intra_clip_tracker"
    class_name: str = Field(min_length=1)
    first_ts_sec: float = Field(ge=0.0)
    last_ts_sec: float = Field(ge=0.0)
    frame_count: int = Field(ge=1)
    gap_count: int = Field(default=0, ge=0)
    continuity_score: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_timestamps(self) -> ObjectTrack:
        if self.last_ts_sec < self.first_ts_sec:
            raise ValueError("last_ts_sec must be >= first_ts_sec")
        return self


class PatrolTrackSummary(SkytraceBaseModel):
    """Persisted run-scoped tracker evidence; tracker IDs are not physical identities."""

    run_id: str = Field(min_length=1)
    tracker_id: int = Field(ge=0)
    identity_scope: Literal["intra_clip_tracker"] = "intra_clip_tracker"
    class_name: str = Field(min_length=1)
    first_ts_sec: float = Field(ge=0.0)
    last_ts_sec: float = Field(ge=0.0)
    first_frame_id: Optional[str] = None
    last_frame_id: Optional[str] = None
    appearance_count: int = Field(ge=1)
    gap_count: int = Field(default=0, ge=0)
    continuity_score: float = Field(ge=0.0, le=1.0)


class EventReview(SkytraceBaseModel):
    """Immutable human-in-the-loop review audit entry for a SecurityEvent."""

    review_id: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    previous_status: ReviewStatus = "unreviewed"
    new_status: ReviewStatus
    reviewer: str = Field(min_length=1)
    notes: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class Alert(SkytraceBaseModel):
    """Deterministic security alert produced by the Python rule engine."""

    alert_id: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    rule_id: str = Field(min_length=1)
    severity: AlertSeverity
    status: AlertStatus = "active"
    suppressed_count: int = Field(default=0, ge=0)
    cooldown_until_ts: Optional[float] = Field(default=None, ge=0.0)
    rule_trace: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class AlertIncidentHistoryEntry(SkytraceBaseModel):
    """Auditable operator transition for one generated alert."""

    previous_status: AlertIncidentStatus
    new_status: AlertIncidentStatus
    note: str = ""
    changed_at: datetime


class AlertIncidentWorkflow(SkytraceBaseModel):
    """Operator-managed alert lifecycle, separate from alert-generation status."""

    alert_id: str = Field(min_length=1)
    status: AlertIncidentStatus
    active_at: datetime
    acknowledged_at: Optional[datetime] = None
    investigating_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    investigation_note: str = ""
    updated_at: datetime
    history: list[AlertIncidentHistoryEntry] = Field(default_factory=list)


# --- Event DNA Sub-Models ---


class DataOriginInfo(SkytraceBaseModel):
    """Provenance distinguishing real observed media from simulated telemetry."""

    video_source: VideoOrigin = "observed_video"
    telemetry_source: TelemetryOrigin = "simulated_telemetry"


class TemporalWindow(SkytraceBaseModel):
    """Event time interval in media-relative seconds and optional UTC wall clock."""

    start_ts_sec: float = Field(ge=0.0)
    end_ts_sec: float = Field(ge=0.0)
    duration_sec: float = Field(ge=0.0)
    start_utc: Optional[datetime] = None
    end_utc: Optional[datetime] = None

    @model_validator(mode="after")
    def _validate_window(self) -> TemporalWindow:
        if self.end_ts_sec < self.start_ts_sec:
            raise ValueError("end_ts_sec must be >= start_ts_sec")
        return self


class KeyframeRef(SkytraceBaseModel):
    """Reference to a saved evidence keyframe image."""

    frame_id: str = Field(min_length=1)
    role: Literal["entry", "peak_confidence", "exit", "periodic"] = "peak_confidence"
    image_path: str = Field(min_length=1)


class DetectionSummary(SkytraceBaseModel):
    """Aggregated detector statistics across an event's frames."""

    primary_class: str = Field(min_length=1)
    observation_count: int = Field(ge=1)
    high_conf_count: int = Field(default=0, ge=0)
    low_conf_count: int = Field(default=0, ge=0)
    mean_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    model: str = Field(default="yolov8n.pt", min_length=1)


class VisualSimilarityCandidate(SkytraceBaseModel):
    """Cross-clip or post-occlusion appearance candidate; never verified physical identity."""

    candidate_event_id: str = Field(min_length=1)
    candidate_tracker_id: Optional[int] = Field(default=None, ge=0)
    similarity_score: float = Field(ge=0.0, le=1.0)
    method: str = Field(default="hsv_aspect_descriptor", min_length=1)
    is_identity_verified: Literal[False] = False
    disclaimer: str = "Visual similarity only; does not establish physical identity."


class TrackingSummary(SkytraceBaseModel):
    """Tracking lineage for an event, scoped strictly to intra-clip tracking."""

    identity_scope: Literal["intra_clip_tracker"] = "intra_clip_tracker"
    tracker_id: Optional[int] = Field(default=None, ge=0)
    track_continuity_score: float = Field(default=1.0, ge=0.0, le=1.0)
    track_gaps: int = Field(default=0, ge=0)
    visual_similarity_candidates: list[VisualSimilarityCandidate] = Field(default_factory=list)


class TelemetrySummary(SkytraceBaseModel):
    """Telemetry context synchronized across an event's time window."""

    telemetry_quality: TelemetryQuality = "missing"
    sample_ids: list[int] = Field(default_factory=list)
    mean_altitude_m: Optional[float] = None
    lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    heading_deg: Optional[float] = Field(default=None, ge=0.0, le=360.0)
    drone_speed_mps: Optional[float] = Field(default=None, ge=0.0)
    battery_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)


class ZoneInfo(SkytraceBaseModel):
    """Monitored zone metadata and coordinate frame specification."""

    zone_id: str = Field(min_length=1)
    zone_label: str = Field(min_length=1)
    restriction_level: RestrictionLevel = "monitored"
    coordinate_frame: Literal["image_normalized", "telemetry_site_xy"] = "image_normalized"


class VLMContext(SkytraceBaseModel):
    """Contextual visual description from modular VLM or deterministic fallback."""

    status: VLMStatus = "skipped"
    provider: str = "none"
    scene_summary: str = ""
    observed_activity: str = ""
    salient_attributes: list[str] = Field(default_factory=list)
    attribute_certainty: Literal["visual_attribute_uncertain", "unavailable"] = (
        "visual_attribute_uncertain"
    )


class VLMAnalysisRecord(SkytraceBaseModel):
    """Frame-level VLM observation persisted in vlm_analyses."""

    vlm_id: str = Field(min_length=1)
    frame_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    status: VLMStatus
    scene_summary: str = ""
    observed_activity: str = ""
    visible_objects: list[str] = Field(default_factory=list)
    direct_observations: list[str] = Field(default_factory=list)
    ai_interpretations: list[str] = Field(default_factory=list)
    salient_attributes: list[str] = Field(default_factory=list)
    zone_context: str = ""
    relevant_events: list[str] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    latency_ms: Optional[float] = Field(default=None, ge=0.0)
    error_message: Optional[str] = None


class RuleEvaluation(SkytraceBaseModel):
    """Deterministic Python rule evaluation trace attached to an event."""

    triggered: bool = False
    rule_id: str = "NONE"
    rule_version: str = "1.0"
    thresholds: dict[str, Any] = Field(default_factory=dict)
    observed: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


class ConfidenceAndQuality(SkytraceBaseModel):
    """Composite evidence quality rating and explicit degradation flags."""

    overall_confidence: float = Field(ge=0.0, le=1.0)
    evidence_quality: EvidenceQuality = "medium"
    degradation_flags: list[str] = Field(default_factory=list)


class AlertHistoryItem(SkytraceBaseModel):
    """Summary of an alert linked to this event inside Event DNA."""

    alert_id: str = Field(min_length=1)
    severity: AlertSeverity
    status: AlertStatus
    suppressed_duplicates: int = Field(default=0, ge=0)
    created_at: datetime


class ReviewSummary(SkytraceBaseModel):
    """Current human review disposition plus full append-only review trail."""

    current_status: ReviewStatus = "unreviewed"
    history: list[EventReview] = Field(default_factory=list)


class EventDNA(SkytraceBaseModel):
    """Complete evidence provenance graph linking perception, telemetry, rules, and review."""

    event_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    event_type: str = Field(default="activity", min_length=1)
    data_origin: DataOriginInfo
    temporal: TemporalWindow
    source_frame_ids: list[str] = Field(default_factory=list)
    related_observation_ids: list[str] = Field(default_factory=list)
    keyframes: list[KeyframeRef] = Field(default_factory=list)
    detections: DetectionSummary
    tracking: TrackingSummary
    entity_references: list[str] = Field(default_factory=list)
    candidate_matches: list[HistoricalCandidateMatch] = Field(default_factory=list)
    telemetry: TelemetrySummary = Field(default_factory=TelemetrySummary)
    zone: ZoneInfo
    vlm_context: VLMContext = Field(default_factory=VLMContext)
    rule_evaluation: RuleEvaluation = Field(default_factory=RuleEvaluation)
    triggered_rules: list[RuleEvaluation] = Field(default_factory=list)
    confidence_and_quality: ConfidenceAndQuality
    alert_history: list[AlertHistoryItem] = Field(default_factory=list)
    review_status: ReviewSummary = Field(default_factory=ReviewSummary)


class SecurityEvent(SkytraceBaseModel):
    """Persisted security event combining queryable columns with full Event DNA."""

    event_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    tracker_id: Optional[int] = Field(default=None, ge=0)
    primary_class: str = Field(min_length=1)
    zone_id: str = Field(min_length=1)
    start_ts_sec: float = Field(ge=0.0)
    end_ts_sec: float = Field(ge=0.0)
    duration_sec: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_quality: EvidenceQuality = "medium"
    degradation_flags: list[str] = Field(default_factory=list)
    review_status: ReviewStatus = "unreviewed"
    summary_text: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    dna: EventDNA

    @field_validator("summary_text")
    @classmethod
    def _default_summary_text(cls, value: str) -> str:
        return value

    @model_validator(mode="after")
    def _validate_dna_consistency(self) -> SecurityEvent:
        if self.end_ts_sec < self.start_ts_sec:
            raise ValueError("end_ts_sec must be >= start_ts_sec")
        if self.dna.event_id != self.event_id:
            raise ValueError("dna.event_id must match event_id")
        if self.dna.run_id != self.run_id:
            raise ValueError("dna.run_id must match run_id")
        if self.dna.zone.zone_id != self.zone_id:
            raise ValueError("dna.zone.zone_id must match zone_id")
        return self


# --- Milestone 5: Unified Perception & Entity Intelligence ---


class NormalizedBBox(SkytraceBaseModel):
    """Normalized [0..1] image bounding box for visual observations only."""

    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_box(self) -> NormalizedBBox:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("NormalizedBBox must satisfy x1 < x2 and y1 < y2")
        return self


class UnifiedObservation(SkytraceBaseModel):
    """Canonical observation contract shared by visual (YOLO/VLM) and text perception."""

    observation_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    frame_id: str = Field(min_length=1)
    timestamp_sec: float = Field(ge=0.0)
    source_type: ObservationSourceType
    object_label: str = Field(min_length=1)
    attributes: dict[str, Any] = Field(default_factory=dict)
    color: Optional[str] = None
    vehicle_make_model: Optional[str] = None
    bbox: Optional[NormalizedBBox] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confidence_tier: Optional[ConfidenceTier] = None
    tracker_id: Optional[int] = Field(default=None, ge=0)
    detection_id: Optional[str] = None
    description: str = ""
    zone_id: Optional[str] = None
    uncertainty_notes: list[str] = Field(default_factory=list)
    descriptor: Optional[list[float]] = None
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_source_constraints(self) -> UnifiedObservation:
        if self.source_type == "text":
            if self.bbox is not None:
                raise ValueError("Text observations must not invent bounding boxes")
            if self.confidence is not None:
                raise ValueError("Text observations must not invent visual confidence scores")
        return self


class EntityProfile(SkytraceBaseModel):
    """Historical entity cluster tracking repeated appearances without claiming verified physical identity."""

    entity_id: str = Field(min_length=1)
    object_label: str = Field(min_length=1)
    identity_status: EntityMatchKind = "unverified_entity"
    canonical_attributes: dict[str, Any] = Field(default_factory=dict)
    first_seen_ts_sec: float = Field(ge=0.0)
    last_seen_ts_sec: float = Field(ge=0.0)
    visit_count: int = Field(default=1, ge=1)
    patrol_ids: list[str] = Field(default_factory=list)
    frame_ids: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_timestamps(self) -> EntityProfile:
        if self.last_seen_ts_sec < self.first_seen_ts_sec:
            raise ValueError("last_seen_ts_sec must be >= first_seen_ts_sec")
        if self.object_label.strip().lower() == "person" and len(set(self.patrol_ids)) > 1:
            raise ValueError(
                "Privacy constraint violation: person entities must remain scoped to a single patrol."
            )
        return self


class EntityAppearance(SkytraceBaseModel):
    """Links an observation to an EntityProfile with explicit identity uncertainty."""

    appearance_id: str = Field(min_length=1)
    entity_id: str = Field(min_length=1)
    observation_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    frame_id: str = Field(min_length=1)
    timestamp_sec: float = Field(ge=0.0)
    match_kind: EntityMatchKind
    identity_confidence: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1)


class HistoricalCandidateMatch(SkytraceBaseModel):
    """Explainable uncertain match against a prior historical entity."""

    candidate_entity_id: str = Field(min_length=1)
    match_kind: EntityMatchKind = "candidate_historical_match"
    identity_confidence: float = Field(ge=0.0, lt=1.0)
    matched_attributes: list[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1)
    is_identity_verified: Literal[False] = False
    disclaimer: str = (
        "Candidate historical match based on available attributes only; "
        "physical identity is unverified."
    )


EventDNA.model_rebuild()
SecurityEvent.model_rebuild()
