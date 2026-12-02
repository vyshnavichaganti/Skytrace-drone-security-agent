"""Hierarchical derived summaries preserving raw event and frame provenance."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Optional

from pydantic import BaseModel, Field

from backend.app.memory.repository import EventMemoryRepository
from backend.app.schemas import Alert, EntityProfile, Frame, PatrolRun, SecurityEvent, UnifiedObservation


class FrameObservationSummary(BaseModel):
    """Derived summary of a single frame's observations."""

    frame_id: str
    frame_index: int
    timestamp_sec: float
    zone_ids: list[str] = Field(default_factory=list)
    object_labels: list[str] = Field(default_factory=list)
    observation_ids: list[str] = Field(default_factory=list)
    summary_text: str


class TimeBucketSummary(BaseModel):
    """Derived minute-level or hour-level patrol summary preserving source IDs."""

    granularity: str
    bucket_index: int = Field(ge=0)
    bucket_label: str
    start_ts_sec: float = Field(ge=0.0)
    end_ts_sec: float = Field(ge=0.0)
    observation_count: int = Field(ge=0)
    object_counts: dict[str, int] = Field(default_factory=dict)
    event_ids: list[str] = Field(default_factory=list)
    frame_ids: list[str] = Field(default_factory=list)
    observation_ids: list[str] = Field(default_factory=list)
    summary_text: str


class EventLevelSummary(BaseModel):
    """Derived event summary retaining full Event DNA identifiers."""

    event_id: str
    zone_id: str
    zone_label: str
    primary_class: str
    start_ts_sec: float
    end_ts_sec: float
    duration_sec: float
    source_frame_ids: list[str] = Field(default_factory=list)
    related_observation_ids: list[str] = Field(default_factory=list)
    triggered_rule_ids: list[str] = Field(default_factory=list)
    evidence_quality: str
    summary_text: str


class PatrolSummary(BaseModel):
    """Hierarchical patrol summary with one-sentence overview and full source provenance."""

    run_id: str
    status: str
    video_origin: str
    telemetry_origin: str
    frames_count: int = Field(ge=0)
    observations_count: int = Field(ge=0)
    events_count: int = Field(ge=0)
    alerts_count: int = Field(ge=0)
    suppressed_alerts_count: int = Field(ge=0)
    entities_count: int = Field(ge=0)
    one_sentence_summary: str
    frame_summaries: list[FrameObservationSummary] = Field(default_factory=list)
    minute_summaries: list[TimeBucketSummary] = Field(default_factory=list)
    hour_summaries: list[TimeBucketSummary] = Field(default_factory=list)
    event_summaries: list[EventLevelSummary] = Field(default_factory=list)
    alert_ids: list[str] = Field(default_factory=list)
    source_event_ids: list[str] = Field(default_factory=list)
    source_frame_ids: list[str] = Field(default_factory=list)
    telemetry_quality_counts: dict[str, int] = Field(default_factory=dict)
    missing_telemetry_frame_ids: list[str] = Field(default_factory=list)
    stale_telemetry_frame_ids: list[str] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)


class HierarchicalSummarizer:
    """Computes read-only hierarchical summaries from stored SQLite records."""

    def __init__(self, repo: EventMemoryRepository) -> None:
        self.repo = repo

    def _build_time_buckets(
        self,
        *,
        granularity: str,
        bucket_width_sec: float,
        observations: list[UnifiedObservation],
        events: list[SecurityEvent],
    ) -> list[TimeBucketSummary]:
        if not observations and not events:
            return []

        obs_by_bucket: dict[int, list[UnifiedObservation]] = defaultdict(list)
        for obs in observations:
            b_idx = int(obs.timestamp_sec // bucket_width_sec)
            obs_by_bucket[b_idx].append(obs)

        events_by_bucket: dict[int, list[SecurityEvent]] = defaultdict(list)
        for evt in events:
            b_idx = int(evt.start_ts_sec // bucket_width_sec)
            events_by_bucket[b_idx].append(evt)

        bucket_indices = sorted(set(obs_by_bucket.keys()) | set(events_by_bucket.keys()))
        summaries: list[TimeBucketSummary] = []

        for b_idx in bucket_indices:
            b_obs = obs_by_bucket.get(b_idx, [])
            b_events = events_by_bucket.get(b_idx, [])
            obj_counts = dict(sorted(Counter(o.object_label for o in b_obs).items()))
            frame_ids = list(
                dict.fromkeys(
                    [o.frame_id for o in b_obs]
                    + [fid for e in b_events for fid in e.dna.source_frame_ids]
                )
            )
            event_ids = [e.event_id for e in b_events]
            obs_ids = [o.observation_id for o in b_obs]
            start_s = round(b_idx * bucket_width_sec, 2)
            end_s = round((b_idx + 1) * bucket_width_sec, 2)
            prefix = "min" if granularity == "minute" else "hr"
            label = f"{prefix}_{b_idx:02d} ({start_s:.0f}s-{end_s:.0f}s)"
            counts_str = ", ".join(f"{k}={v}" for k, v in obj_counts.items()) or "none"
            summaries.append(
                TimeBucketSummary(
                    granularity=granularity,
                    bucket_index=b_idx,
                    bucket_label=label,
                    start_ts_sec=start_s,
                    end_ts_sec=end_s,
                    observation_count=len(b_obs),
                    object_counts=obj_counts,
                    event_ids=event_ids,
                    frame_ids=frame_ids,
                    observation_ids=obs_ids,
                    summary_text=(
                        f"{label}: {len(b_obs)} observation(s) [{counts_str}], "
                        f"{len(event_ids)} event(s)."
                    ),
                )
            )
        return summaries

    def summarize_patrol(self, run_id: str) -> Optional[PatrolSummary]:
        """Generate a read-only hierarchical summary for an existing patrol run."""
        run: Optional[PatrolRun] = self.repo.get_patrol_run(run_id)
        if run is None:
            return None

        frames: list[Frame] = self.repo.list_frames(run_id)
        observations: list[UnifiedObservation] = self.repo.list_observations(
            run_id=run_id, limit=5000
        )
        events: list[SecurityEvent] = self.repo.list_events(run_id=run_id, limit=1000)
        alerts: list[Alert] = self.repo.list_alerts(run_id=run_id, limit=1000)
        appearances = self.repo.list_entity_appearances(run_id=run_id, limit=5000)
        entity_ids = list(dict.fromkeys(a.entity_id for a in appearances))

        obs_by_frame: dict[str, list[UnifiedObservation]] = defaultdict(list)
        for obs in observations:
            obs_by_frame[obs.frame_id].append(obs)

        frame_summaries: list[FrameObservationSummary] = []
        for f in frames:
            f_obs = obs_by_frame.get(f.frame_id, [])
            zones = list(dict.fromkeys(o.zone_id for o in f_obs if o.zone_id))
            labels = list(dict.fromkeys(o.object_label for o in f_obs))
            obs_ids = [o.observation_id for o in f_obs]
            desc = (
                f_obs[0].description
                if f_obs and f_obs[0].description
                else f"Frame {f.frame_index} at t={f.timestamp_sec:.1f}s ({len(f_obs)} observation(s))."
            )
            frame_summaries.append(
                FrameObservationSummary(
                    frame_id=f.frame_id,
                    frame_index=f.frame_index,
                    timestamp_sec=f.timestamp_sec,
                    zone_ids=zones,
                    object_labels=labels,
                    observation_ids=obs_ids,
                    summary_text=desc,
                )
            )

        event_summaries: list[EventLevelSummary] = []
        for evt in events:
            trig_rules = [r.rule_id for r in evt.dna.triggered_rules if r.triggered]
            if not trig_rules and evt.dna.rule_evaluation.triggered:
                trig_rules = [evt.dna.rule_evaluation.rule_id]
            event_summaries.append(
                EventLevelSummary(
                    event_id=evt.event_id,
                    zone_id=evt.zone_id,
                    zone_label=evt.dna.zone.zone_label,
                    primary_class=evt.primary_class,
                    start_ts_sec=evt.start_ts_sec,
                    end_ts_sec=evt.end_ts_sec,
                    duration_sec=evt.duration_sec,
                    source_frame_ids=evt.dna.source_frame_ids,
                    related_observation_ids=evt.dna.related_observation_ids,
                    triggered_rule_ids=trig_rules,
                    evidence_quality=evt.evidence_quality,
                    summary_text=evt.summary_text,
                )
            )

        minute_summaries = self._build_time_buckets(
            granularity="minute",
            bucket_width_sec=60.0,
            observations=observations,
            events=events,
        )
        hour_summaries = self._build_time_buckets(
            granularity="hour",
            bucket_width_sec=3600.0,
            observations=observations,
            events=events,
        )

        uncertainty_notes: list[str] = []
        if run.video_origin == "synthetic_scenario":
            uncertainty_notes.append("Source observations originate from a simulated text scenario.")
        if run.telemetry_origin in {"simulated_telemetry", "none"}:
            uncertainty_notes.append(f"Telemetry provenance is '{run.telemetry_origin}'.")
        for evt in events:
            for flag in evt.degradation_flags:
                uncertainty_notes.append(flag)
        uncertainty_notes = list(dict.fromkeys(uncertainty_notes))

        suppressed_total = sum(a.suppressed_count for a in alerts)
        top_zones = ", ".join(dict.fromkeys(e.zone_id for e in events[:3])) or "no assigned zones"
        if alerts:
            rules_str = ", ".join(dict.fromkeys(a.rule_id for a in alerts))
            one_sentence = (
                f"Patrol '{run_id}' indexed {len(frames)} frame(s), recorded {len(observations)} observation(s) "
                f"across {len(events)} correlated event(s) ({top_zones}), and triggered {len(alerts)} deterministic "
                f"security alert(s) [{rules_str}] ({suppressed_total} duplicate(s) suppressed)."
            )
        else:
            one_sentence = (
                f"Patrol '{run_id}' indexed {len(frames)} frame(s) with {len(observations)} observation(s) "
                f"across {len(events)} event(s) ({top_zones}) and triggered zero security alerts."
            )

        tel_counts = dict(Counter(f.telemetry_quality for f in frames))
        missing_tel_frames = [f.frame_id for f in frames if f.telemetry_quality == "missing"]
        stale_tel_frames = [f.frame_id for f in frames if f.telemetry_quality == "stale"]

        return PatrolSummary(
            run_id=run.run_id,
            status=run.status,
            video_origin=run.video_origin,
            telemetry_origin=run.telemetry_origin,
            frames_count=len(frames),
            observations_count=len(observations),
            events_count=len(events),
            alerts_count=len(alerts),
            suppressed_alerts_count=suppressed_total,
            entities_count=len(entity_ids),
            one_sentence_summary=one_sentence,
            frame_summaries=frame_summaries,
            minute_summaries=minute_summaries,
            hour_summaries=hour_summaries,
            event_summaries=event_summaries,
            alert_ids=[a.alert_id for a in alerts],
            source_event_ids=[e.event_id for e in events],
            source_frame_ids=[f.frame_id for f in frames],
            telemetry_quality_counts=tel_counts,
            missing_telemetry_frame_ids=missing_tel_frames,
            stale_telemetry_frame_ids=stale_tel_frames,
            uncertainty_notes=uncertainty_notes,
        )
