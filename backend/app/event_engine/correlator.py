"""Temporal event correlation and Event DNA assembly across text and visual observations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from backend.app.alerts.engine import AlertEngine, AlertEvaluationOutcome
from backend.app.event_engine.entity_tracker import EntityResolutionResult, EntityTracker
from backend.app.event_engine.zone_manager import ZoneManager, ZoneResolution
from backend.app.memory.repository import EventMemoryRepository
from backend.app.schemas import (
    Alert,
    ConfidenceAndQuality,
    DataOriginInfo,
    DetectionSummary,
    EventDNA,
    EvidenceQuality,
    Frame,
    HistoricalCandidateMatch,
    KeyframeRef,
    ObjectTrack,
    PatrolRun,
    RuleEvaluation,
    SecurityEvent,
    TelemetryQuality,
    TelemetrySample,
    TelemetrySummary,
    TemporalWindow,
    TrackingSummary,
    UnifiedObservation,
    VLMAnalysisRecord,
    VLMContext,
    ZoneInfo,
)
from backend.app.telemetry.sync import SyncedTelemetry, TelemetrySynchronizer

_SEVERITY_RANK = {"critical": 4, "high": 3, "medium": 2, "low": 1}


@dataclass
class _CorrelationBucket:
    event_id: str
    run_id: str
    zone: ZoneResolution
    primary_class: str
    tracker_id: Optional[int]
    observations: list[UnifiedObservation] = field(default_factory=list)
    entity_results: list[EntityResolutionResult] = field(default_factory=list)
    synced_telemetry: list[SyncedTelemetry] = field(default_factory=list)
    frames: list[Frame] = field(default_factory=list)

    @property
    def start_ts_sec(self) -> float:
        return min(o.timestamp_sec for o in self.observations)

    @property
    def end_ts_sec(self) -> float:
        return max(o.timestamp_sec for o in self.observations)


class CorrelationStepResult(BaseModel):
    """Result of correlating a single observation into an event and evaluating alerts."""

    event: SecurityEvent
    entity_result: EntityResolutionResult
    zone_resolution: ZoneResolution
    alert_outcome: AlertEvaluationOutcome


class CorrelationBatchResult(BaseModel):
    """Aggregated outcome of processing a sequence of observations."""

    events: list[SecurityEvent] = Field(default_factory=list)
    alerts_created: list[Alert] = Field(default_factory=list)
    suppressed_alert_ids: list[str] = Field(default_factory=list)
    entity_results: list[EntityResolutionResult] = Field(default_factory=list)


class TemporalEventCorrelator:
    """Groups observations into correlated SecurityEvents with complete Event DNA and alerts."""

    def __init__(
        self,
        repo: EventMemoryRepository,
        *,
        zone_manager: Optional[ZoneManager] = None,
        entity_tracker: Optional[EntityTracker] = None,
        alert_engine: Optional[AlertEngine] = None,
        max_event_gap_sec: float = 120.0,
        exact_match_tolerance_sec: float = 0.5,
        max_sync_delta_sec: float = 2.0,
        stale_tolerance_sec: Optional[float] = None,
    ) -> None:
        if max_event_gap_sec < 0.0:
            raise ValueError("max_event_gap_sec must be >= 0.0")

        self.repo = repo
        self.zone_manager = zone_manager or ZoneManager.from_yaml()
        self.entity_tracker = entity_tracker or EntityTracker(repo)
        self.alert_engine = alert_engine or AlertEngine(repo)
        self.max_event_gap_sec = max_event_gap_sec
        self.exact_match_tolerance_sec = exact_match_tolerance_sec
        self.max_sync_delta_sec = max_sync_delta_sec
        self.stale_tolerance_sec = stale_tolerance_sec

        self._event_seq_by_run: dict[str, int] = {}
        self._active_buckets: dict[tuple[str, str, str], _CorrelationBucket] = {}
        self._syncers_by_run: dict[str, TelemetrySynchronizer] = {}
        self._runs_cache: dict[str, Optional[PatrolRun]] = {}
        self._tracks_cache: dict[tuple[str, int], ObjectTrack] = {}
        self._vlm_cache: dict[str, Optional[VLMAnalysisRecord]] = {}

    def _next_event_id(self, run_id: str) -> str:
        if run_id not in self._event_seq_by_run:
            existing = len(self.repo.list_events(run_id=run_id, limit=10000))
            self._event_seq_by_run[run_id] = existing
        self._event_seq_by_run[run_id] += 1
        return f"evt_{run_id}_{self._event_seq_by_run[run_id]:04d}"

    def _get_patrol_run(self, run_id: str) -> Optional[PatrolRun]:
        if run_id not in self._runs_cache:
            self._runs_cache[run_id] = self.repo.get_patrol_run(run_id)
        return self._runs_cache[run_id]

    def _get_synchronizer(
        self,
        run_id: str,
        override_samples: Optional[list[TelemetrySample]] = None,
    ) -> TelemetrySynchronizer:
        if override_samples is not None:
            return TelemetrySynchronizer(
                override_samples,
                exact_match_tolerance_sec=self.exact_match_tolerance_sec,
                max_sync_delta_sec=self.max_sync_delta_sec,
                stale_tolerance_sec=self.stale_tolerance_sec,
            )
        if run_id not in self._syncers_by_run:
            samples = self.repo.list_telemetry_samples(run_id)
            self._syncers_by_run[run_id] = TelemetrySynchronizer(
                samples,
                exact_match_tolerance_sec=self.exact_match_tolerance_sec,
                max_sync_delta_sec=self.max_sync_delta_sec,
                stale_tolerance_sec=self.stale_tolerance_sec,
            )
        return self._syncers_by_run[run_id]

    def _get_track(self, run_id: str, tracker_id: Optional[int]) -> Optional[ObjectTrack]:
        if tracker_id is None:
            return None
        key = (run_id, tracker_id)
        if key not in self._tracks_cache:
            for tr in self.repo.list_tracks_for_run(run_id):
                self._tracks_cache[(run_id, tr.tracker_id)] = tr
        return self._tracks_cache.get(key)

    def _get_vlm(self, frame_id: str) -> Optional[VLMAnalysisRecord]:
        if frame_id not in self._vlm_cache:
            recs = self.repo.list_vlm_analyses_for_frame(frame_id)
            self._vlm_cache[frame_id] = recs[0] if recs else None
        return self._vlm_cache[frame_id]

    def _correlation_key(
        self,
        obs: UnifiedObservation,
        zone: ZoneResolution,
        entity_res: EntityResolutionResult,
    ) -> tuple[str, str, str]:
        if obs.source_type == "visual" and obs.tracker_id is not None:
            subject = f"track:{obs.tracker_id}"
        elif obs.object_label != "unknown":
            subject = f"entity:{entity_res.entity.entity_id}"
        else:
            subject = f"label:{obs.object_label}"
        return (obs.run_id, zone.zone_id, subject)

    def _infer_event_type(self, bucket: _CorrelationBucket, duration_sec: float) -> str:
        if bucket.zone.restriction_level == "restricted":
            return "restricted_zone_activity"
        if bucket.primary_class == "unknown":
            return "unknown_observation"
        activities = {
            str(o.attributes.get("activity", "")).lower()
            for o in bucket.observations
            if o.attributes.get("activity")
        }
        if duration_sec > 0.0 and (
            activities & {"parked", "idling", "stopped", "stationary", "remains", "remaining", "loitering"}
        ):
            return "stationary_presence"
        return "patrol_observation"

    def _build_event(
        self,
        bucket: _CorrelationBucket,
        *,
        wall_clock_override: Optional[datetime] = None,
    ) -> SecurityEvent:
        run = self._get_patrol_run(bucket.run_id)
        start_ts = round(bucket.start_ts_sec, 6)
        end_ts = round(bucket.end_ts_sec, 6)
        duration = round(max(0.0, end_ts - start_ts), 6)

        frame_ids = list(dict.fromkeys(o.frame_id for o in bucket.observations))
        obs_ids = [o.observation_id for o in bucket.observations]

        # Resolve wall-clock timestamps only when confirmed frame wall_ts_utc or override exists
        wall_times = [f.wall_ts_utc for f in bucket.frames if f.wall_ts_utc is not None]
        start_utc = min(wall_times) if wall_times else wall_clock_override
        end_utc = max(wall_times) if wall_times else wall_clock_override

        keyframes: list[KeyframeRef] = []
        seen_kf: set[str] = set()
        for f in bucket.frames:
            if f.keyframe_path and f.frame_id not in seen_kf:
                seen_kf.add(f.frame_id)
                role = "entry" if not keyframes else "periodic"
                keyframes.append(
                    KeyframeRef(frame_id=f.frame_id, role=role, image_path=f.keyframe_path)
                )

        visual_confs = [o.confidence for o in bucket.observations if o.confidence is not None]
        has_visual = any(o.source_type == "visual" for o in bucket.observations)
        has_text = any(o.source_type == "text" for o in bucket.observations)

        if has_visual:
            high_cnt = sum(1 for o in bucket.observations if o.confidence_tier == "high")
            low_cnt = sum(
                1 for o in bucket.observations if o.confidence_tier == "low_confidence_candidate"
            )
            mean_conf = round(sum(visual_confs) / len(visual_confs), 4) if visual_confs else None
            max_conf = round(max(visual_confs), 4) if visual_confs else None
            det_model = (
                run.pipeline_metrics.get("detector_model", "yolov8n.pt")
                if run and isinstance(run.pipeline_metrics, dict)
                else "yolov8n.pt"
            )
        else:
            high_cnt = 0
            low_cnt = 0
            mean_conf = None
            max_conf = None
            det_model = "text_perceiver"

        track_obj = self._get_track(bucket.run_id, bucket.tracker_id)
        track_score = track_obj.continuity_score if track_obj else 1.0
        track_gaps = track_obj.gap_count if track_obj else 0

        entity_refs = list(dict.fromkeys(er.entity.entity_id for er in bucket.entity_results))
        candidate_matches: list[HistoricalCandidateMatch] = []
        seen_cands: set[str] = set()
        for er in bucket.entity_results:
            for cm in er.candidate_matches:
                if cm.candidate_entity_id not in seen_cands:
                    seen_cands.add(cm.candidate_entity_id)
                    candidate_matches.append(cm)

        # Telemetry aggregation (never invent coordinates when missing)
        valid_synced = [st for st in bucket.synced_telemetry if st.telemetry_quality != "missing" and st.sample is not None]
        if valid_synced:
            qualities = {st.telemetry_quality for st in valid_synced}
            if qualities == {"matched"}:
                tel_quality: TelemetryQuality = "matched"
            elif qualities == {"stale"}:
                tel_quality = "stale"
            else:
                tel_quality = "interpolated"
            sample_ids = list(
                dict.fromkeys(
                    st.nearest_sample_id for st in valid_synced if st.nearest_sample_id is not None
                )
            )
            alts = [st.sample.alt_m for st in valid_synced if st.sample and st.sample.alt_m is not None]
            lats = [st.sample.lat for st in valid_synced if st.sample and st.sample.lat is not None]
            lons = [st.sample.lon for st in valid_synced if st.sample and st.sample.lon is not None]
            headings = [st.sample.heading_deg for st in valid_synced if st.sample and st.sample.heading_deg is not None]
            speeds = [st.sample.speed_mps for st in valid_synced if st.sample and st.sample.speed_mps is not None]
            batteries = [st.sample.battery_pct for st in valid_synced if st.sample and st.sample.battery_pct is not None]
            tel_summary = TelemetrySummary(
                telemetry_quality=tel_quality,
                sample_ids=sample_ids,
                mean_altitude_m=round(sum(alts) / len(alts), 3) if alts else None,
                lat=round(lats[-1], 7) if lats else None,
                lon=round(lons[-1], 7) if lons else None,
                heading_deg=round(headings[-1], 2) if headings else None,
                drone_speed_mps=round(speeds[-1], 3) if speeds else None,
                battery_pct=round(batteries[-1], 2) if batteries else None,
            )
        else:
            tel_summary = TelemetrySummary(telemetry_quality="missing")

        # VLM context aggregation (if visual keyframes have VLM records)
        vlm_records = [v for fid in frame_ids if (v := self._get_vlm(fid)) is not None]
        if vlm_records:
            best_vlm = next((v for v in vlm_records if v.status == "ok"), vlm_records[0])
            vlm_context = VLMContext(
                status=best_vlm.status,
                provider=best_vlm.provider,
                scene_summary=best_vlm.scene_summary,
                observed_activity=best_vlm.observed_activity,
                salient_attributes=best_vlm.salient_attributes,
                attribute_certainty="visual_attribute_uncertain" if best_vlm.status == "ok" else "unavailable",
            )
        else:
            vlm_context = VLMContext(
                status="skipped",
                provider="text_perceiver" if has_text and not has_visual else "none",
                scene_summary=bucket.observations[-1].description,
                attribute_certainty="unavailable",
            )

        degradation_flags: list[str] = []
        if tel_summary.telemetry_quality == "missing":
            degradation_flags.append("missing_telemetry")
        elif tel_summary.telemetry_quality == "stale":
            degradation_flags.append("stale_telemetry")
        if has_text and not has_visual:
            degradation_flags.append("text_simulated_input")
        if bucket.zone.location_certainty == "missing":
            degradation_flags.append("missing_location")
        if has_visual and high_cnt == 0:
            degradation_flags.append("low_confidence_detections_only")
        if bucket.primary_class == "unknown":
            degradation_flags.append("unknown_object_present")
        if candidate_matches:
            degradation_flags.append("unverified_entity_identity")
        if vlm_context.status == "fallback":
            degradation_flags.append("vlm_fallback")
        degradation_flags = list(dict.fromkeys(degradation_flags))

        if has_visual and mean_conf is not None:
            overall_conf = round(
                mean_conf * (0.85 if tel_summary.telemetry_quality == "missing" else 1.0),
                4,
            )
        else:
            base = 0.75
            if bucket.zone.location_certainty == "missing":
                base -= 0.15
            if bucket.primary_class == "unknown":
                base -= 0.25
            if tel_summary.telemetry_quality == "missing":
                base -= 0.05
            overall_conf = round(max(0.10, base), 4)

        if (
            "missing_location" in degradation_flags
            or "unknown_object_present" in degradation_flags
            or "low_confidence_detections_only" in degradation_flags
        ):
            ev_quality: EvidenceQuality = "degraded"
        elif (
            "text_simulated_input" in degradation_flags
            or "missing_telemetry" in degradation_flags
            or "vlm_fallback" in degradation_flags
        ):
            ev_quality = "medium"
        else:
            ev_quality = "high"

        event_type = self._infer_event_type(bucket, duration)
        summary_text = (
            f"{bucket.primary_class} observed in {bucket.zone.zone_label} "
            f"from t={start_ts:.1f}s to t={end_ts:.1f}s ({len(bucket.observations)} observation(s))."
        )
        if bucket.observations[-1].description:
            summary_text = f"{summary_text} Latest: {bucket.observations[-1].description}"

        data_origin = DataOriginInfo(
            video_source=run.video_origin if run else ("synthetic_scenario" if has_text else "observed_video"),
            telemetry_source=run.telemetry_origin if run else "none",
        )

        dna = EventDNA(
            event_id=bucket.event_id,
            run_id=bucket.run_id,
            event_type=event_type,
            data_origin=data_origin,
            temporal=TemporalWindow(
                start_ts_sec=start_ts,
                end_ts_sec=end_ts,
                duration_sec=duration,
                start_utc=start_utc,
                end_utc=end_utc,
            ),
            source_frame_ids=frame_ids,
            related_observation_ids=obs_ids,
            keyframes=keyframes,
            detections=DetectionSummary(
                primary_class=bucket.primary_class,
                observation_count=len(bucket.observations),
                high_conf_count=high_cnt,
                low_conf_count=low_cnt,
                mean_confidence=mean_conf,
                max_confidence=max_conf,
                model=str(det_model),
            ),
            tracking=TrackingSummary(
                identity_scope="intra_clip_tracker",
                tracker_id=bucket.tracker_id,
                track_continuity_score=track_score,
                track_gaps=track_gaps,
            ),
            entity_references=entity_refs,
            candidate_matches=candidate_matches,
            telemetry=tel_summary,
            zone=ZoneInfo(
                zone_id=bucket.zone.zone_id,
                zone_label=bucket.zone.zone_label,
                restriction_level=bucket.zone.restriction_level,
                coordinate_frame=bucket.zone.coordinate_frame,
            ),
            vlm_context=vlm_context,
            confidence_and_quality=ConfidenceAndQuality(
                overall_confidence=overall_conf,
                evidence_quality=ev_quality,
                degradation_flags=degradation_flags,
            ),
        )

        return SecurityEvent(
            event_id=bucket.event_id,
            run_id=bucket.run_id,
            tracker_id=bucket.tracker_id,
            primary_class=bucket.primary_class,
            zone_id=bucket.zone.zone_id,
            start_ts_sec=start_ts,
            end_ts_sec=end_ts,
            duration_sec=duration,
            confidence=overall_conf,
            evidence_quality=ev_quality,
            degradation_flags=degradation_flags,
            review_status="unreviewed",
            summary_text=summary_text,
            dna=dna,
        )

    def process_observation(
        self,
        obs: UnifiedObservation,
        *,
        telemetry_samples: Optional[list[TelemetrySample]] = None,
        frames_by_id: Optional[dict[str, Frame]] = None,
        wall_clock_override: Optional[datetime] = None,
    ) -> CorrelationStepResult:
        """Incrementally correlate one observation, assemble Event DNA, and evaluate alerts."""
        syncer = self._get_synchronizer(obs.run_id, telemetry_samples)
        synced = syncer.sync(obs.timestamp_sec)

        frame: Optional[Frame] = (
            frames_by_id.get(obs.frame_id)
            if frames_by_id is not None
            else self.repo.get_frame(obs.frame_id)
        )

        zone_res = self.zone_manager.resolve_zone(
            obs,
            telemetry=synced.sample,
            telemetry_quality=synced.telemetry_quality,
        )
        entity_res = self.entity_tracker.process_observation(obs)
        key = self._correlation_key(obs, zone_res, entity_res)

        bucket = self._active_buckets.get(key)
        if bucket is not None and (obs.timestamp_sec - bucket.end_ts_sec) <= self.max_event_gap_sec:
            bucket.observations.append(obs)
            bucket.entity_results.append(entity_res)
            bucket.synced_telemetry.append(synced)
            if frame is not None:
                bucket.frames.append(frame)
        else:
            event_id = self._next_event_id(obs.run_id)
            bucket = _CorrelationBucket(
                event_id=event_id,
                run_id=obs.run_id,
                zone=zone_res,
                primary_class=obs.object_label,
                tracker_id=obs.tracker_id if obs.source_type == "visual" else None,
                observations=[obs],
                entity_results=[entity_res],
                synced_telemetry=[synced],
                frames=[frame] if frame is not None else [],
            )
            self._active_buckets[key] = bucket

        # 1. Build provisional SecurityEvent + Event DNA
        provisional_event = self._build_event(bucket, wall_clock_override=wall_clock_override)

        # 2. Evaluate deterministic rules against current event & observations
        evaluated_rules = self.alert_engine.evaluate_event_rules(
            provisional_event,
            bucket.observations,
            zone_res,
            bucket.entity_results,
        )
        triggered = [reval for reval, _, _ in evaluated_rules if reval.triggered]
        if triggered:
            primary_rule = max(
                [(reval, sev) for reval, sev, _ in evaluated_rules if reval.triggered],
                key=lambda item: _SEVERITY_RANK.get(item[1], 0),
            )[0]
        else:
            primary_rule = RuleEvaluation(
                triggered=False,
                rule_id="NONE",
                rule_version=self.alert_engine.rules.version,
                reason="No deterministic security rule triggered.",
            )

        updated_dna = provisional_event.dna.model_copy(
            update={
                "rule_evaluation": primary_rule,
                "triggered_rules": triggered,
            }
        )
        event_to_save = provisional_event.model_copy(update={"dna": updated_dna})

        # 3. Persist SecurityEvent before emitting Alerts (FK requirement)
        self.repo.upsert_event(event_to_save)

        # 4. Emit or suppress Alerts deterministically
        alert_outcome = self.alert_engine.process_alerts_for_event(
            event_to_save,
            bucket.observations,
            zone_res,
            bucket.entity_results,
            evaluated_rules=evaluated_rules,
        )

        # 5. Reload synchronized Event DNA including latest alert_history
        final_event = self.repo.get_event(event_to_save.event_id) or event_to_save
        return CorrelationStepResult(
            event=final_event,
            entity_result=entity_res,
            zone_resolution=zone_res,
            alert_outcome=alert_outcome,
        )

    def process_observations(
        self,
        observations: list[UnifiedObservation],
        *,
        telemetry_samples: Optional[list[TelemetrySample]] = None,
        frames_by_id: Optional[dict[str, Frame]] = None,
        wall_clock_override: Optional[datetime] = None,
    ) -> CorrelationBatchResult:
        """Process a batch of observations chronologically and return consolidated events and alerts."""
        ordered = sorted(observations, key=lambda o: (o.run_id, o.timestamp_sec, o.observation_id))
        latest_events: dict[str, SecurityEvent] = {}
        alerts_by_id: dict[str, Alert] = {}
        suppressed_ids: list[str] = []
        entity_results: list[EntityResolutionResult] = []

        for obs in ordered:
            step = self.process_observation(
                obs,
                telemetry_samples=telemetry_samples,
                frames_by_id=frames_by_id,
                wall_clock_override=wall_clock_override,
            )
            latest_events[step.event.event_id] = step.event
            entity_results.append(step.entity_result)
            for alert in step.alert_outcome.alerts_created:
                alerts_by_id[alert.alert_id] = alert
            suppressed_ids.extend(step.alert_outcome.suppressed_alert_ids)

        return CorrelationBatchResult(
            events=list(latest_events.values()),
            alerts_created=list(alerts_by_id.values()),
            suppressed_alert_ids=suppressed_ids,
            entity_results=entity_results,
        )
