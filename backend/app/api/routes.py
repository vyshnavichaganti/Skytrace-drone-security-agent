"""FastAPI route definitions exposing SKYTRACE intelligence services."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional
from uuid import uuid4

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse

from backend.app.agents.state import AnalystResponse, RecommendedAction
from backend.app.agents.summarizer import HierarchicalSummarizer
from backend.app.alerts.engine import AlertEngine
from backend.app.api.deps import ServiceContainer, get_services
from backend.app.api.schemas import (
    AnalystAskRequest,
    AnalystSummaryRequest,
    AlertIncidentTransitionRequest,
    DashboardSummaryResponse,
    EntityHistoryResponse,
    EventDetailResponse,
    EventReviewRequest,
    HealthResponse,
    PatrolDetailResponse,
    PatrolFrameItem,
    ScenarioInfo,
    ScenarioRunRequest,
    ScenarioRunResponse,
)
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.memory.db import InvalidAlertTransitionError, RecordNotFoundError
from backend.app.perception.text_perceiver import ingest_text_scenario, load_text_scenario
from backend.app.schemas import (
    Alert,
    AlertIncidentWorkflow,
    AlertSeverity,
    AlertStatus,
    EntityProfile,
    EventDNA,
    EventReview,
    ObservationSourceType,
    PatrolRun,
    ReviewStatus,
    SecurityEvent,
    TelemetryQuality,
    TelemetrySample,
    UnifiedObservation,
)

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_CANONICAL_SCENARIO_ORDER: tuple[str, ...] = (
    "01_night_loiter",
    "02_f150_repeat_entry",
    "03_normal_day",
)
_CANONICAL_RANK = {name: idx for idx, name in enumerate(_CANONICAL_SCENARIO_ORDER)}

router = APIRouter()


def _list_available_scenarios(scenarios_dir: Path) -> list[ScenarioInfo]:
    if not scenarios_dir.exists() or not scenarios_dir.is_dir():
        return []
    candidate_paths = [
        p
        for p in sorted(scenarios_dir.iterdir())
        if p.is_file() and p.suffix.lower() in {".json", ".yaml", ".yml"}
    ]
    items: list[ScenarioInfo] = []
    for path in candidate_paths:
        try:
            scen = load_text_scenario(path)
            group: Literal["canonical", "evaluation"] = (
                "canonical" if path.stem in _CANONICAL_RANK else "evaluation"
            )
            items.append(
                ScenarioInfo(
                    scenario_name=path.stem,
                    scenario_id=scen.scenario_id,
                    title=scen.title,
                    category=scen.category,
                    description=scen.description,
                    frame_count=len(scen.frames),
                    group=group,
                )
            )
        except Exception:
            continue
    items.sort(
        key=lambda sc: (
            0 if sc.scenario_name in _CANONICAL_RANK else 1,
            _CANONICAL_RANK.get(sc.scenario_name, 0),
            sc.scenario_name,
        )
    )
    return items


def _ensure_patrol_exists(services: ServiceContainer, run_id: str) -> PatrolRun:
    run = services.repo.get_patrol_run(run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Patrol run '{run_id}' not found.",
        )
    return run


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health_check(services: ServiceContainer = Depends(get_services)) -> HealthResponse:
    db_health = services.repo.check_health()
    scenarios = _list_available_scenarios(services.scenarios_dir)
    ok = db_health["database_ok"] and db_health["fts5_ok"]
    return HealthResponse(
        status="ok" if ok else "degraded",
        database_ok=db_health["database_ok"],
        fts5_ok=db_health["fts5_ok"],
        llm_configured=services.analyst.llm is not None,
        analyst_mode="gemini_llm" if services.analyst.llm is not None else "deterministic_fallback",
        available_scenarios_count=len(scenarios),
    )


@router.get("/api/dashboard/summary", response_model=DashboardSummaryResponse, tags=["dashboard"])
def get_dashboard_summary(
    services: ServiceContainer = Depends(get_services),
) -> DashboardSummaryResponse:
    counts = services.repo.get_dashboard_counts()
    recent_alerts = services.repo.list_alerts(limit=10)
    recent_patrols = services.repo.list_patrol_runs(limit=10)
    scenarios = _list_available_scenarios(services.scenarios_dir)
    patrol_latest_telemetry: dict[str, TelemetrySample] = {}
    patrol_latest_telemetry_quality: dict[str, TelemetryQuality] = {}
    patrol_summaries_brief: dict[str, dict[str, Any]] = {}
    for run in recent_patrols:
        samples = services.repo.list_telemetry_samples(run.run_id)
        if samples:
            patrol_latest_telemetry[run.run_id] = samples[-1]
        p_frames = services.repo.list_frames(run.run_id)
        if p_frames:
            latest_frame = max(p_frames, key=lambda frame: frame.timestamp_sec)
            patrol_latest_telemetry_quality[run.run_id] = latest_frame.telemetry_quality
        p_events = services.repo.list_events(run_id=run.run_id, limit=500)
        p_alerts = services.repo.list_alerts(run_id=run.run_id, limit=500)
        first_wall = next((f.wall_ts_utc.isoformat() for f in p_frames if f.wall_ts_utc is not None), None)
        patrol_summaries_brief[run.run_id] = {
            "frames_count": len(p_frames),
            "events_count": len(p_events),
            "alerts_count": len(p_alerts),
            "high_alerts": sum(1 for a in p_alerts if a.severity == "high"),
            "medium_alerts": sum(1 for a in p_alerts if a.severity == "medium"),
            "first_wall_ts_utc": first_wall,
        }

    alert_incident_times: dict[str, dict[str, Any]] = {}
    seen_evts: dict[str, Optional[SecurityEvent]] = {}
    for alert in recent_alerts:
        if alert.event_id not in seen_evts:
            seen_evts[alert.event_id] = services.repo.get_event(alert.event_id)
        evt = seen_evts[alert.event_id]
        if evt is not None:
            alert_incident_times[alert.alert_id] = {
                "start_utc": evt.dna.temporal.start_utc.isoformat() if evt.dna.temporal.start_utc else None,
                "end_utc": evt.dna.temporal.end_utc.isoformat() if evt.dna.temporal.end_utc else None,
                "zone_id": evt.zone_id,
                "zone_label": evt.dna.zone.zone_label,
                "primary_class": evt.primary_class,
            }

    return DashboardSummaryResponse(
        total_patrols=counts["total_patrols"],
        total_frames=counts["total_frames"],
        total_observations=counts["total_observations"],
        total_events=counts["total_events"],
        total_alerts=counts["total_alerts"],
        total_suppressed_alerts=counts["total_suppressed_alerts"],
        severity_breakdown=counts["severity_breakdown"],
        recent_alerts=recent_alerts,
        recent_patrols=recent_patrols,
        available_scenarios=scenarios,
        patrol_latest_telemetry=patrol_latest_telemetry,
        patrol_latest_telemetry_quality=patrol_latest_telemetry_quality,
        alert_incident_times=alert_incident_times,
        patrol_summaries_brief=patrol_summaries_brief,
    )


@router.get("/api/patrols", response_model=list[PatrolRun], tags=["patrols"])
def list_patrols(
    limit: int = Query(default=50, ge=1, le=200),
    services: ServiceContainer = Depends(get_services),
) -> list[PatrolRun]:
    return services.repo.list_patrol_runs(limit=limit)


@router.get("/api/patrols/{run_id}", response_model=PatrolDetailResponse, tags=["patrols"])
def get_patrol_detail(
    run_id: str,
    services: ServiceContainer = Depends(get_services),
) -> PatrolDetailResponse:
    _ensure_patrol_exists(services, run_id)
    summary = HierarchicalSummarizer(services.repo).summarize_patrol(run_id)
    assert summary is not None
    run = services.repo.get_patrol_run(run_id)
    assert run is not None
    patrol_alerts = services.repo.list_alerts(run_id=run_id, limit=1000)
    sev_breakdown = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for alert in patrol_alerts:
        sev_breakdown[alert.severity] = sev_breakdown.get(alert.severity, 0) + 1
    return PatrolDetailResponse(
        run=run,
        frames_count=summary.frames_count,
        observations_count=summary.observations_count,
        events_count=summary.events_count,
        alerts_count=summary.alerts_count,
        suppressed_alerts_count=summary.suppressed_alerts_count,
        severity_breakdown=sev_breakdown,
        one_sentence_summary=summary.one_sentence_summary,
        tracks=services.repo.list_patrol_track_summaries(run_id),
    )


@router.get("/api/patrols/{run_id}/frames", response_model=list[PatrolFrameItem], tags=["patrols"])
def list_patrol_frames(
    run_id: str,
    services: ServiceContainer = Depends(get_services),
) -> list[PatrolFrameItem]:
    _ensure_patrol_exists(services, run_id)
    frames = services.repo.list_frames(run_id)
    obs_list = services.repo.list_observations(run_id=run_id, limit=5000)
    telemetry_by_id = {
        s.sample_id: s
        for s in services.repo.list_telemetry_samples(run_id)
        if s.sample_id is not None
    }
    frame_references = services.repo.get_patrol_frame_references(run_id)

    by_frame: dict[str, list[UnifiedObservation]] = {}
    for obs in obs_list:
        by_frame.setdefault(obs.frame_id, []).append(obs)

    items: list[PatrolFrameItem] = []
    for frame in frames:
        f_obs = by_frame.get(frame.frame_id, [])
        image_url: Optional[str] = None
        if frame.keyframe_path and Path(frame.keyframe_path).exists():
            image_url = f"/api/artifacts/frames/{run_id}/{Path(frame.keyframe_path).name}"
        event_ids, alert_ids = frame_references.get(frame.frame_id, ([], []))
        items.append(
            PatrolFrameItem(
                frame=frame,
                observation_count=len(f_obs),
                descriptions=list(dict.fromkeys(o.description for o in f_obs if o.description)),
                zone_ids=list(dict.fromkeys(o.zone_id for o in f_obs if o.zone_id)),
                object_labels=list(dict.fromkeys(o.object_label for o in f_obs)),
                frame_image_url=image_url,
                telemetry=(
                    telemetry_by_id.get(frame.telemetry_sample_id)
                    if frame.telemetry_sample_id is not None
                    else None
                ),
                event_ids=event_ids,
                alert_ids=alert_ids,
            )
        )
    return items


@router.get(
    "/api/patrols/{run_id}/observations",
    response_model=list[UnifiedObservation],
    tags=["patrols"],
)
def list_patrol_observations(
    run_id: str,
    object_label: Optional[str] = Query(default=None),
    zone_id: Optional[str] = Query(default=None),
    source_type: Optional[ObservationSourceType] = Query(default=None),
    start_ts_sec: Optional[float] = Query(default=None, ge=0.0),
    end_ts_sec: Optional[float] = Query(default=None, ge=0.0),
    q: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    services: ServiceContainer = Depends(get_services),
) -> list[UnifiedObservation]:
    _ensure_patrol_exists(services, run_id)
    if start_ts_sec is not None and end_ts_sec is not None and end_ts_sec < start_ts_sec:
        raise HTTPException(
            status_code=422,
            detail="end_ts_sec must be >= start_ts_sec.",
        )

    if q is not None:
        return services.repo.search_observations_fts(
            q.strip(),
            run_id=run_id,
            object_label=object_label,
            source_type=source_type,
            zone_id=zone_id,
            start_ts_sec=start_ts_sec,
            end_ts_sec=end_ts_sec,
            limit=limit,
        )

    return services.repo.list_observations(
        run_id=run_id,
        object_label=object_label,
        zone_id=zone_id,
        source_type=source_type,
        start_ts_sec=start_ts_sec,
        end_ts_sec=end_ts_sec,
        limit=limit,
    )


@router.get("/api/patrols/{run_id}/events", response_model=list[SecurityEvent], tags=["patrols"])
def list_patrol_events(
    run_id: str,
    zone_id: Optional[str] = Query(default=None),
    rule_id: Optional[str] = Query(default=None),
    review_status: Optional[ReviewStatus] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    services: ServiceContainer = Depends(get_services),
) -> list[SecurityEvent]:
    _ensure_patrol_exists(services, run_id)
    return services.repo.list_events(
        run_id=run_id,
        zone_id=zone_id,
        rule_id=rule_id,
        review_status=review_status,
        limit=limit,
    )


@router.get("/api/patrols/{run_id}/alerts", response_model=list[Alert], tags=["patrols"])
def list_patrol_alerts(
    run_id: str,
    severity: Optional[AlertSeverity] = Query(default=None),
    alert_status: Optional[AlertStatus] = Query(default=None, alias="status"),
    rule_id: Optional[str] = Query(default=None),
    limit: int = Query(default=500, ge=1, le=1000),
    services: ServiceContainer = Depends(get_services),
) -> list[Alert]:
    _ensure_patrol_exists(services, run_id)
    return services.repo.list_alerts(
        run_id=run_id,
        severity=severity,
        status=alert_status,
        rule_id=rule_id,
        limit=limit,
    )


@router.get(
    "/api/alerts/{alert_id}/workflow",
    response_model=AlertIncidentWorkflow,
    tags=["alerts"],
)
def get_alert_incident_workflow(
    alert_id: str,
    services: ServiceContainer = Depends(get_services),
) -> AlertIncidentWorkflow:
    workflow = services.repo.get_alert_incident_workflow(alert_id)
    if workflow is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert '{alert_id}' not found.",
        )
    return workflow


@router.post(
    "/api/alerts/{alert_id}/workflow",
    response_model=AlertIncidentWorkflow,
    tags=["alerts"],
)
def transition_alert_incident_workflow(
    alert_id: str,
    body: AlertIncidentTransitionRequest,
    services: ServiceContainer = Depends(get_services),
) -> AlertIncidentWorkflow:
    try:
        return services.repo.transition_alert_incident_workflow(
            alert_id,
            body.new_status,
            investigation_note=body.investigation_note,
        )
    except RecordNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InvalidAlertTransitionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


def _build_event_recommended_actions(
    event: SecurityEvent,
    alerts: list[Alert],
    entities: list[EntityProfile],
) -> list[RecommendedAction]:
    """Derive strictly evidence-grounded advisory recommendations for event investigation."""
    recs: list[RecommendedAction] = []
    caveat_parts: list[str] = list(event.degradation_flags[:3])
    if event.dna.candidate_matches:
        caveat_parts.append("Candidate historical match only; physical identity is unverified.")
    caveat = "; ".join(dict.fromkeys(caveat_parts)) if caveat_parts else None

    seen_rules: set[str] = set()
    for al in alerts:
        if al.rule_id in seen_rules:
            continue
        seen_rules.add(al.rule_id)
        frame_refs = list(al.rule_trace.get("frame_ids", [])[:3]) or list(event.dna.source_frame_ids[:3])
        sup_ids = list(dict.fromkeys([al.alert_id, event.event_id, *frame_refs]))
        if al.rule_id == "RULE_RESTRICTED_ZONE_ENTRY":
            recs.append(
                RecommendedAction(
                    action="Request human operator verification of restricted-zone frames before dispatching security response.",
                    rationale=f"High-severity alert {al.alert_id} fired for restricted-zone entry on {event.event_id}.",
                    supporting_ids=sup_ids,
                    requires_human_authorization=True,
                    uncertainty_caveat=caveat,
                )
            )
        elif al.rule_id == "RULE_LOITERING":
            recs.append(
                RecommendedAction(
                    action="Review gatehouse/access logs for the sustained dwell window and authorize operator check if unauthorized.",
                    rationale=f"Loitering alert {al.alert_id} exceeded dwell threshold on {event.event_id} ({event.duration_sec:.1f}s).",
                    supporting_ids=sup_ids,
                    requires_human_authorization=True,
                    uncertainty_caveat=caveat,
                )
            )
        elif al.rule_id == "RULE_AFTER_HOURS_ACTIVITY":
            recs.append(
                RecommendedAction(
                    action="Verify whether scheduled night personnel or maintenance authorization covers this window.",
                    rationale=f"After-hours rule {al.alert_id} triggered against timestamped observations in {event.event_id}.",
                    supporting_ids=sup_ids,
                    requires_human_authorization=True,
                    uncertainty_caveat=caveat,
                )
            )
        elif al.rule_id == "RULE_REPEAT_ENTRY":
            recs.append(
                RecommendedAction(
                    action="Compare vehicle descriptors/plates visually across cited patrol frames before escalating; do not treat candidate link as verified identity.",
                    rationale=f"Repeat-entry alert {al.alert_id} flagged unverified candidate repeat visits on {event.event_id}.",
                    supporting_ids=sup_ids,
                    requires_human_authorization=True,
                    uncertainty_caveat="Candidate historical match only; physical identity is unverified.",
                )
            )

    if not recs:
        sup_ids = list(dict.fromkeys([event.event_id, *event.dna.source_frame_ids[:3]]))
        if "missing_telemetry" in event.degradation_flags or "stale_telemetry" in event.degradation_flags:
            recs.append(
                RecommendedAction(
                    action="Verify drone position/clock manually against patrol telemetry before relying on zone classification.",
                    rationale=f"Event {event.event_id} has degraded telemetry ({', '.join(event.degradation_flags)}) with zero triggered security alerts.",
                    supporting_ids=sup_ids,
                    requires_human_authorization=True,
                    uncertainty_caveat=caveat,
                )
            )
        else:
            recs.append(
                RecommendedAction(
                    action="No security alert triggered; record operator disposition ('confirmed' or 'false_positive') if audit sign-off is required.",
                    rationale=f"Routine event {event.event_id} ({event.primary_class} in {event.dna.zone.zone_label}) triggered zero deterministic rules.",
                    supporting_ids=sup_ids,
                    requires_human_authorization=True,
                    uncertainty_caveat=caveat,
                )
            )
    return recs


@router.get("/api/events/{event_id}", response_model=EventDetailResponse, tags=["events"])
def get_event_detail(
    event_id: str,
    services: ServiceContainer = Depends(get_services),
) -> EventDetailResponse:
    event = services.repo.get_event(event_id)
    if event is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Event '{event_id}' not found.",
        )
    observations = [
        obs
        for oid in event.dna.related_observation_ids
        if (obs := services.repo.get_observation(oid)) is not None
    ]
    alerts = services.repo.list_alerts(event_id=event_id, limit=50)
    alert_incident_workflows = services.repo.list_alert_incident_workflows(
        [alert.alert_id for alert in alerts]
    )
    entities = [
        ent
        for eid in event.dna.entity_references
        if (ent := services.repo.get_entity(eid)) is not None
    ]
    recommended_actions = _build_event_recommended_actions(event, alerts, entities)
    return EventDetailResponse(
        event=event,
        observations=observations,
        alerts=alerts,
        alert_incident_workflows=alert_incident_workflows,
        entities=entities,
        recommended_actions=recommended_actions,
    )


@router.get("/api/events/{event_id}/dna", response_model=EventDNA, tags=["events"])
def get_event_dna(
    event_id: str,
    services: ServiceContainer = Depends(get_services),
) -> EventDNA:
    dna = services.repo.get_event_dna(event_id)
    if dna is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Event '{event_id}' not found.",
        )
    return dna


@router.post("/api/events/{event_id}/review", response_model=EventReview, tags=["events"])
def submit_event_review(
    event_id: str,
    body: EventReviewRequest,
    services: ServiceContainer = Depends(get_services),
) -> EventReview:
    review = EventReview(
        review_id=f"rev_{uuid4().hex[:10]}",
        event_id=event_id,
        new_status=body.new_status,
        reviewer=body.reviewer,
        notes=body.notes,
    )
    try:
        return services.repo.add_event_review(review)
    except RecordNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/api/entities/{entity_id}/history",
    response_model=EntityHistoryResponse,
    tags=["entities"],
)
def get_entity_history(
    entity_id: str,
    services: ServiceContainer = Depends(get_services),
) -> EntityHistoryResponse:
    entity = services.repo.get_entity(entity_id)
    if entity is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Entity '{entity_id}' not found.",
        )
    appearances = services.repo.list_entity_appearances(entity_id=entity_id, limit=500)
    is_person = entity.object_label.strip().lower() == "person"
    if is_person and entity.patrol_ids:
        allowed_run = entity.patrol_ids[0]
        appearances = [a for a in appearances if a.run_id == allowed_run]
    observations = [
        obs
        for app in appearances
        if (obs := services.repo.get_observation(app.observation_id)) is not None
    ]
    disclaimer = (
        "Person tracking is strictly restricted to a single patrol for temporal analysis; "
        "cross-patrol person linking and persistent clothing-based identity are disabled, and identity is never verified."
        if is_person
        else (
            "Cross-patrol or non-tracked vehicle associations represent candidate historical matches "
            "only and do not establish verified physical identity."
        )
    )
    return EntityHistoryResponse(
        entity=entity,
        appearances=appearances,
        observations=observations,
        is_identity_verified=False,
        uncertainty_disclaimer=disclaimer,
    )


@router.post("/api/analyst/ask", response_model=AnalystResponse, tags=["analyst"])
def analyst_ask(
    body: AnalystAskRequest,
    services: ServiceContainer = Depends(get_services),
) -> AnalystResponse:
    if body.run_id is not None:
        _ensure_patrol_exists(services, body.run_id)
    return services.analyst.ask(
        body.question,
        run_id=body.run_id,
        conversation_history=body.conversation_history,
    )


@router.post("/api/analyst/summary", response_model=AnalystResponse, tags=["analyst"])
def analyst_summary(
    body: AnalystSummaryRequest,
    services: ServiceContainer = Depends(get_services),
) -> AnalystResponse:
    _ensure_patrol_exists(services, body.run_id)
    return services.analyst.ask(
        "Summarize the important events during this drone patrol.",
        run_id=body.run_id,
    )


@router.get("/api/scenarios", response_model=list[ScenarioInfo], tags=["scenarios"])
def list_scenarios(services: ServiceContainer = Depends(get_services)) -> list[ScenarioInfo]:
    return _list_available_scenarios(services.scenarios_dir)


@router.post(
    "/api/scenarios/{scenario_name}/run",
    response_model=ScenarioRunResponse,
    tags=["scenarios"],
)
def run_simulated_scenario(
    scenario_name: str,
    body: Optional[ScenarioRunRequest] = Body(default=None),
    services: ServiceContainer = Depends(get_services),
) -> ScenarioRunResponse:
    clean_name = re.sub(r"\.(?:json|ya?ml)$", "", scenario_name, flags=re.IGNORECASE)
    if ".." in clean_name or not _SAFE_NAME_RE.match(clean_name):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid scenario name format.",
        )

    scenarios_root = services.scenarios_dir.resolve()
    scenario_path: Optional[Path] = None
    for ext in (".json", ".yaml", ".yml"):
        candidate = (services.scenarios_dir / f"{clean_name}{ext}").resolve()
        if candidate.parent == scenarios_root and candidate.exists() and candidate.is_file():
            scenario_path = candidate
            break
    if scenario_path is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Simulated scenario '{scenario_name}' not found.",
        )

    scenario = load_text_scenario(scenario_path)
    requested_run_id = body.run_id if body and body.run_id else None
    prior_canonical: Optional[PatrolRun] = None
    if requested_run_id:
        if services.repo.get_patrol_run(requested_run_id) is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Patrol run '{requested_run_id}' already exists.",
            )
        active_run_id = requested_run_id
    else:
        active_run_id = f"run_{scenario.scenario_id}_{uuid4().hex[:6]}"
        prior_canonical = services.repo.find_canonical_patrol_for_scenario(scenario.scenario_id)

    is_replay = prior_canonical is not None
    canonical_run_id = prior_canonical.run_id if prior_canonical is not None else active_run_id

    exact_tol = (
        scenario.telemetry_exact_match_tolerance_sec
        if scenario.telemetry_exact_match_tolerance_sec is not None
        else services.settings.telemetry_exact_match_tolerance_sec
    )
    max_tol = (
        scenario.telemetry_max_sync_delta_sec
        if scenario.telemetry_max_sync_delta_sec is not None
        else services.settings.max_telemetry_sync_delta_sec
    )
    stale_tol = (
        scenario.telemetry_stale_tolerance_sec
        if scenario.telemetry_stale_tolerance_sec is not None
        else services.settings.stale_telemetry_sync_delta_sec
    )

    ingest_res = ingest_text_scenario(
        services.repo,
        scenario,
        run_id=active_run_id,
        video_origin="synthetic_replay" if is_replay else "synthetic_scenario",
        exact_match_tolerance_sec=exact_tol,
        max_sync_delta_sec=max_tol,
        stale_tolerance_sec=stale_tol,
    )
    alert_engine = AlertEngine(
        services.repo,
        rules=services.rules_registry,
        replay_canonical_run_id=prior_canonical.run_id if prior_canonical is not None else None,
    )
    correlator = TemporalEventCorrelator(
        services.repo,
        zone_manager=services.zone_manager,
        alert_engine=alert_engine,
        exact_match_tolerance_sec=exact_tol,
        max_sync_delta_sec=max_tol,
        stale_tolerance_sec=stale_tol,
    )
    corr_res = correlator.process_observations(ingest_res.observations)

    # Read actual persisted SQLite counts so API responses always agree with DB/Dashboard reads
    persisted_frames = services.repo.list_frames(active_run_id)
    persisted_observations = services.repo.list_observations(run_id=active_run_id, limit=10000)
    persisted_events = services.repo.list_events(run_id=active_run_id, limit=500)
    persisted_alerts = services.repo.list_alerts(run_id=active_run_id, limit=500)
    unique_suppressed_ids = list(dict.fromkeys(corr_res.suppressed_alert_ids))
    persisted_suppressed_count = (
        len(unique_suppressed_ids)
        if is_replay
        else sum(a.suppressed_count for a in persisted_alerts)
    )

    updated_run = services.repo.update_patrol_run(
        active_run_id,
        status="completed",
        completed_at=datetime.now(timezone.utc),
        pipeline_metrics={
            **(ingest_res.run.pipeline_metrics or {}),
            "frames_indexed": len(persisted_frames),
            "observations_count": len(persisted_observations),
            "events_count": len(persisted_events),
            "alerts_created_count": len(persisted_alerts),
            "suppressed_alerts_count": persisted_suppressed_count,
            "idempotency_key": f"scenario:{scenario.scenario_id}",
            "is_replay": is_replay,
            "canonical_run_id": canonical_run_id,
        },
    )

    return ScenarioRunResponse(
        scenario_name=clean_name,
        run=updated_run,
        frames_count=len(persisted_frames),
        observations_count=len(persisted_observations),
        events_count=len(persisted_events),
        alerts_created_count=len(persisted_alerts),
        suppressed_alerts_count=persisted_suppressed_count,
        events=persisted_events,
        alerts=persisted_alerts,
        executed_at=datetime.now(timezone.utc),
    )


@router.get("/api/artifacts/frames/{run_id}/{filename}", tags=["artifacts"])
def get_frame_artifact(
    run_id: str,
    filename: str,
    services: ServiceContainer = Depends(get_services),
) -> FileResponse:
    if ".." in run_id or ".." in filename or not _SAFE_NAME_RE.match(run_id) or not _SAFE_NAME_RE.match(filename):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid artifact path.")
    frames_root = (services.settings.artifacts_dir / "frames" / run_id).resolve()
    target = (frames_root / filename).resolve()
    if target.parent != frames_root or not target.exists() or not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frame image not found.")
    return FileResponse(target, media_type="image/jpeg")
