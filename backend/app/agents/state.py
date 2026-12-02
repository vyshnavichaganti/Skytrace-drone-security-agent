"""Typed LangGraph state and response models for the SKYTRACE analyst agent."""

from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

AnalystMode = Literal["gemini_llm", "deterministic_fallback"]
QuestionIntent = Literal[
    "greeting_or_help",
    "clarification_needed",
    "entrance_or_zone",
    "entity_repeat",
    "loitering_dwell",
    "alert_explanation",
    "evidence_inspection",
    "patrol_summary",
    "telemetry_audit",
    "frame_search",
    "general_investigation",
]


class ConversationTurn(BaseModel):
    """Verified conversational context from an earlier analyst Q&A turn."""

    question: str
    answer: str
    intent: QuestionIntent
    active_zone_id: Optional[str] = None
    active_object_label: Optional[str] = None
    active_event_ids: list[str] = Field(default_factory=list)
    active_alert_ids: list[str] = Field(default_factory=list)
    active_entity_ids: list[str] = Field(default_factory=list)


class RecommendedAction(BaseModel):
    """Advisory security recommendation grounded in evidence; never auto-authorizes action."""

    action: str
    rationale: str
    supporting_ids: list[str] = Field(default_factory=list)
    requires_human_authorization: Literal[True] = True
    uncertainty_caveat: Optional[str] = None


class AnalystResponse(BaseModel):
    """Structured, citation-validated output returned by SecurityAnalystAgent."""

    question: str
    run_id: Optional[str] = None
    intent: QuestionIntent
    mode_used: AnalystMode
    answer: str
    has_sufficient_evidence: bool
    cited_event_ids: list[str] = Field(default_factory=list)
    cited_frame_ids: list[str] = Field(default_factory=list)
    cited_observation_ids: list[str] = Field(default_factory=list)
    cited_alert_ids: list[str] = Field(default_factory=list)
    cited_timestamps: list[float] = Field(default_factory=list)
    recommended_actions: list[RecommendedAction] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)
    patrol_summary: Optional[dict[str, Any]] = None
    conversation_history: list[ConversationTurn] = Field(default_factory=list)


class AnalystGraphState(TypedDict, total=False):
    """Explicit LangGraph state dictionary passed across workflow nodes."""

    question: str
    run_id: Optional[str]
    conversation_history: list[dict[str, Any]]
    intent: QuestionIntent
    resolved_filters: dict[str, Any]
    tool_calls: list[dict[str, Any]]
    retrieved_evidence: dict[str, Any]
    valid_event_ids: list[str]
    valid_frame_ids: list[str]
    valid_observation_ids: list[str]
    valid_alert_ids: list[str]
    valid_entity_ids: list[str]
    valid_run_ids: list[str]
    valid_timestamps: list[float]
    has_sufficient_evidence: bool
    evidence_gaps: list[str]
    uncertainty_notes: list[str]
    raw_answer: str
    final_answer: str
    mode_used: AnalystMode
