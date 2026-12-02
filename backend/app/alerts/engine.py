"""Deterministic Python security rule evaluator and cooldown-aware alert engine."""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union

import yaml
from pydantic import BaseModel, Field

from backend.app.config import PROJECT_ROOT
from backend.app.event_engine.entity_tracker import EntityResolutionResult
from backend.app.event_engine.zone_manager import ZoneResolution
from backend.app.memory.repository import EventMemoryRepository
from backend.app.schemas import (
    Alert,
    AlertSeverity,
    RestrictionLevel,
    RuleEvaluation,
    SecurityEvent,
    UnifiedObservation,
)


class RuleConfigError(Exception):
    """Raised when security rules YAML configuration is missing or invalid."""


class RestrictedZoneRuleConfig(BaseModel):
    enabled: bool = True
    severity: AlertSeverity = "high"
    cooldown_sec: float = Field(default=120.0, ge=0.0)
    restricted_levels: list[RestrictionLevel] = Field(default_factory=lambda: ["restricted"])
    target_classes: list[str] = Field(
        default_factory=lambda: ["person", "car", "truck", "motorcycle", "bus", "drone"]
    )
    min_observations: int = Field(default=1, ge=1)
    require_high_confidence_for_visual: bool = True


class NightLoiterPolicyConfig(BaseModel):
    enabled: bool = True
    severity: AlertSeverity = "high"
    threshold_sec: float = Field(default=300.0, ge=0.0)
    zone_ids: list[str] = Field(default_factory=lambda: ["zone_entrance"])
    target_classes: list[str] = Field(default_factory=lambda: ["person"])
    window_start: str = "00:00"
    window_end: str = "06:00"
    consolidate_after_hours_alert: bool = True


class LoiteringRuleConfig(BaseModel):
    enabled: bool = True
    severity: AlertSeverity = "medium"
    cooldown_sec: float = Field(default=180.0, ge=0.0)
    loiter_threshold_sec: float = Field(default=180.0, ge=0.0)
    monitored_levels: list[RestrictionLevel] = Field(
        default_factory=lambda: ["monitored", "restricted"]
    )
    target_classes: list[str] = Field(
        default_factory=lambda: ["person", "car", "truck", "motorcycle"]
    )
    min_observations: int = Field(default=2, ge=1)
    max_visual_displacement_norm: float = Field(default=0.20, ge=0.0, le=2.0)
    night_loiter_policy: NightLoiterPolicyConfig = Field(default_factory=NightLoiterPolicyConfig)


class AfterHoursRuleConfig(BaseModel):
    enabled: bool = True
    severity: AlertSeverity = "high"
    cooldown_sec: float = Field(default=120.0, ge=0.0)
    after_hours_start: str = "22:00"
    after_hours_end: str = "06:00"
    target_classes: list[str] = Field(
        default_factory=lambda: ["person", "car", "truck", "motorcycle", "bus", "drone"]
    )
    allow_explicit_night_lighting: bool = True
    require_confirmed_time_evidence: bool = True


class RepeatEntryRuleConfig(BaseModel):
    enabled: bool = True
    severity: AlertSeverity = "medium"
    cooldown_sec: float = Field(default=300.0, ge=0.0)
    min_distinct_visits: int = Field(default=2, ge=2)
    monitored_levels: list[RestrictionLevel] = Field(
        default_factory=lambda: ["monitored", "restricted"]
    )
    target_classes: list[str] = Field(
        default_factory=lambda: ["car", "truck", "motorcycle", "bus"]
    )
    min_identity_confidence: float = Field(default=0.70, ge=0.0, le=1.0)


class RulesRegistry(BaseModel):
    """Typed container for all deterministic security rules."""

    version: str = "1.0"
    RULE_RESTRICTED_ZONE_ENTRY: RestrictedZoneRuleConfig = Field(
        default_factory=RestrictedZoneRuleConfig
    )
    RULE_LOITERING: LoiteringRuleConfig = Field(default_factory=LoiteringRuleConfig)
    RULE_AFTER_HOURS_ACTIVITY: AfterHoursRuleConfig = Field(default_factory=AfterHoursRuleConfig)
    RULE_REPEAT_ENTRY: RepeatEntryRuleConfig = Field(default_factory=RepeatEntryRuleConfig)

    @classmethod
    def from_yaml(cls, config_path: Optional[Union[Path, str]] = None) -> RulesRegistry:
        path = (
            Path(config_path)
            if config_path is not None
            else (PROJECT_ROOT / "backend" / "config" / "rules.yaml")
        )
        if not path.exists() or not path.is_file():
            raise RuleConfigError(f"Rules config file not found: {path}")
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise RuleConfigError(f"Invalid YAML in {path}: {exc}") from exc

        rules_block = raw.get("rules")
        if not isinstance(rules_block, dict):
            raise RuleConfigError(f"Rules config {path} must define a 'rules' mapping")

        try:
            return cls(version=str(raw.get("version", "1.0")), **rules_block)
        except Exception as exc:
            raise RuleConfigError(f"Invalid rule configuration in {path}: {exc}") from exc


def _parse_hhmm_minutes(hhmm: str) -> int:
    parts = hhmm.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM time string: '{hhmm}'")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Out-of-range HH:MM time string: '{hhmm}'")
    return hour * 60 + minute


def is_within_after_hours(ts: datetime, start_hhmm: str, end_hhmm: str) -> bool:
    """Return True if timestamp falls inside [start, end), handling midnight crossing."""
    cur_min = ts.hour * 60 + ts.minute
    start_min = _parse_hhmm_minutes(start_hhmm)
    end_min = _parse_hhmm_minutes(end_hhmm)

    if start_min == end_min:
        return True
    if start_min < end_min:
        return start_min <= cur_min < end_min
    # Midnight-crossing window (e.g., 22:00 -> 06:00)
    return cur_min >= start_min or cur_min < end_min


class AlertEvaluationOutcome(BaseModel):
    """Summary of deterministic rule evaluation and alert emission/suppression."""

    evaluations: list[RuleEvaluation] = Field(default_factory=list)
    triggered_rules: list[RuleEvaluation] = Field(default_factory=list)
    alerts_created: list[Alert] = Field(default_factory=list)
    suppressed_alert_ids: list[str] = Field(default_factory=list)


class AlertEngine:
    """Evaluates correlated events deterministically and manages alert cooldown deduplication."""

    def __init__(
        self,
        repo: EventMemoryRepository,
        rules: Optional[RulesRegistry] = None,
        *,
        enable_dedup: bool = True,
        replay_canonical_run_id: Optional[str] = None,
    ) -> None:
        self.repo = repo
        self.rules = rules or RulesRegistry.from_yaml()
        self.enable_dedup = enable_dedup
        self.replay_canonical_run_id = replay_canonical_run_id
        self._alert_seq = len(self.repo.list_alerts(limit=10000))
        # Tracks active alerts by (run_id, rule_id, zone_id, subject_key) -> Alert
        self._active_by_key: dict[tuple[str, str, str, str], Alert] = {}
        # Tracks rules already emitted for a specific continuous event_id
        self._event_rule_alerts: dict[tuple[str, str], Alert] = {}
        self._canonical_replay_alerts: Optional[list[Alert]] = None
        self._replay_suppressed_keys: set[tuple[str, str]] = set()

    def _find_canonical_replay_alert(
        self,
        rule_id: str,
        zone_id: str,
    ) -> Optional[Alert]:
        """Return matching prior alert from canonical run so replays suppress duplicate alerts."""
        if self.replay_canonical_run_id is None:
            return None
        if self._canonical_replay_alerts is None:
            self._canonical_replay_alerts = self.repo.list_alerts(
                run_id=self.replay_canonical_run_id,
                limit=200,
            )
        for prior in self._canonical_replay_alerts:
            if prior.rule_trace.get("zone_id") != zone_id:
                continue
            supporting = prior.rule_trace.get("supporting_rules") or []
            if prior.rule_id == rule_id or rule_id in supporting:
                return prior
        return None

    def _next_alert_id(self, run_id: str) -> str:
        self._alert_seq += 1
        return f"alt_{run_id}_{self._alert_seq:04d}"

    def _qualifying_observations(
        self,
        observations: list[UnifiedObservation],
        *,
        require_high_conf_visual: bool = True,
    ) -> list[UnifiedObservation]:
        return [
            o
            for o in observations
            if o.source_type == "text"
            or (not require_high_conf_visual)
            or (o.confidence_tier == "high")
        ]

    def _subject_key(
        self,
        event: SecurityEvent,
        entity_results: list[EntityResolutionResult],
    ) -> str:
        if event.tracker_id is not None:
            return f"track:{event.tracker_id}"
        if entity_results:
            return f"entity:{entity_results[0].entity.entity_id}"
        return f"class:{event.primary_class}"

    def _evaluate_restricted_zone(
        self,
        event: SecurityEvent,
        observations: list[UnifiedObservation],
        zone: ZoneResolution,
    ) -> tuple[RuleEvaluation, AlertSeverity, float]:
        cfg = self.rules.RULE_RESTRICTED_ZONE_ENTRY
        if not cfg.enabled:
            return RuleEvaluation(triggered=False, rule_id="RULE_RESTRICTED_ZONE_ENTRY"), cfg.severity, cfg.cooldown_sec

        if zone.location_certainty == "missing":
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_RESTRICTED_ZONE_ENTRY",
                    rule_version=self.rules.version,
                    reason="Skipped conservatively: zone location is missing/unassigned.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        if zone.restriction_level not in cfg.restricted_levels:
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_RESTRICTED_ZONE_ENTRY",
                    rule_version=self.rules.version,
                    reason=f"Zone '{zone.zone_id}' has restriction_level='{zone.restriction_level}', not restricted.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        if event.primary_class not in cfg.target_classes:
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_RESTRICTED_ZONE_ENTRY",
                    rule_version=self.rules.version,
                    reason=f"Object class '{event.primary_class}' not in restricted-entry target classes.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        qualifying = [
            o
            for o in observations
            if o.source_type == "text"
            or (not cfg.require_high_confidence_for_visual)
            or (o.confidence_tier == "high")
        ]
        triggered = len(qualifying) >= cfg.min_observations
        reason = (
            f"Detected '{event.primary_class}' inside restricted zone '{zone.zone_label}' "
            f"({len(qualifying)} qualifying observation(s) >= {cfg.min_observations})."
            if triggered
            else f"Insufficient high-confidence observations ({len(qualifying)} < {cfg.min_observations})."
        )
        return (
            RuleEvaluation(
                triggered=triggered,
                rule_id="RULE_RESTRICTED_ZONE_ENTRY",
                rule_version=self.rules.version,
                thresholds={
                    "min_observations": cfg.min_observations,
                    "restricted_levels": cfg.restricted_levels,
                },
                observed={
                    "zone_id": zone.zone_id,
                    "restriction_level": zone.restriction_level,
                    "qualifying_observations": len(qualifying),
                    "location_certainty": zone.location_certainty,
                },
                reason=reason,
            ),
            cfg.severity,
            cfg.cooldown_sec,
        )

    def _matches_night_loiter_policy(
        self,
        event: SecurityEvent,
        observations: list[UnifiedObservation],
        zone: ZoneResolution,
    ) -> bool:
        nlp = self.rules.RULE_LOITERING.night_loiter_policy
        if not nlp.enabled:
            return False
        if zone.zone_id not in nlp.zone_ids or event.primary_class not in nlp.target_classes:
            return False
        wall_ts = event.dna.temporal.start_utc or event.dna.temporal.end_utc
        if wall_ts is not None:
            return is_within_after_hours(wall_ts, nlp.window_start, nlp.window_end)
        lighting_vals = {
            str(o.attributes.get("lighting", "")).lower()
            for o in observations
            if o.attributes.get("lighting")
        }
        return bool(lighting_vals & {"night", "nighttime", "dark", "darkness"})

    def _evaluate_loitering(
        self,
        event: SecurityEvent,
        observations: list[UnifiedObservation],
        zone: ZoneResolution,
    ) -> tuple[RuleEvaluation, AlertSeverity, float]:
        cfg = self.rules.RULE_LOITERING
        if not cfg.enabled:
            return RuleEvaluation(triggered=False, rule_id="RULE_LOITERING"), cfg.severity, cfg.cooldown_sec

        if zone.location_certainty == "missing" or zone.restriction_level not in cfg.monitored_levels:
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_LOITERING",
                    rule_version=self.rules.version,
                    reason="Zone is unassigned or not configured as monitored/restricted for loitering.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        if event.primary_class not in cfg.target_classes:
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_LOITERING",
                    rule_version=self.rules.version,
                    reason=f"Object class '{event.primary_class}' excluded from loitering rule.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        qualifying = self._qualifying_observations(
            observations,
            require_high_conf_visual=True,
        )
        visual_boxes = [o.bbox for o in qualifying if o.bbox is not None]
        displacement_norm: Optional[float] = None
        if len(visual_boxes) >= 2:
            b0, b1 = visual_boxes[0], visual_boxes[-1]
            cx0, cy0 = (b0.x1 + b0.x2) / 2.0, b0.y2
            cx1, cy1 = (b1.x1 + b1.x2) / 2.0, b1.y2
            displacement_norm = round(math.hypot(cx1 - cx0, cy1 - cy0), 4)

        night_policy_active = self._matches_night_loiter_policy(event, observations, zone)
        threshold_sec = (
            cfg.night_loiter_policy.threshold_sec
            if night_policy_active
            else cfg.loiter_threshold_sec
        )
        effective_severity: AlertSeverity = (
            cfg.night_loiter_policy.severity if night_policy_active else cfg.severity
        )

        dwell_ok = event.duration_sec >= threshold_sec
        obs_ok = len(qualifying) >= cfg.min_observations
        disp_ok = (
            displacement_norm is None
            or displacement_norm <= cfg.max_visual_displacement_norm
        )
        triggered = dwell_ok and obs_ok and disp_ok

        policy_tag = "main_gate_night_loiter" if night_policy_active else "standard_loitering"
        reason = (
            f"'{event.primary_class}' remained in '{zone.zone_label}' for {event.duration_sec:.1f}s "
            f"(>= {threshold_sec:.1f}s) across {len(observations)} observation(s)"
            + (" during configurable after-hours main-gate window." if night_policy_active else ".")
            if triggered
            else (
                f"Loitering criteria not met: duration={event.duration_sec:.1f}s "
                f"(threshold={threshold_sec:.1f}s, policy={policy_tag}), obs={len(observations)}, "
                f"displacement={displacement_norm}."
            )
        )
        observed_payload: dict[str, Any] = {
            "dwell_sec": round(event.duration_sec, 3),
            "observation_count": len(observations),
            "net_displacement_norm": displacement_norm,
            "zone_id": zone.zone_id,
            "policy": policy_tag,
        }
        return (
            RuleEvaluation(
                triggered=triggered,
                rule_id="RULE_LOITERING",
                rule_version=self.rules.version,
                thresholds={
                    "loiter_threshold_sec": threshold_sec,
                    "min_observations": cfg.min_observations,
                    "max_visual_displacement_norm": cfg.max_visual_displacement_norm,
                },
                observed=observed_payload,
                reason=reason,
            ),
            effective_severity,
            cfg.cooldown_sec,
        )

    def _evaluate_after_hours(
        self,
        event: SecurityEvent,
        observations: list[UnifiedObservation],
    ) -> tuple[RuleEvaluation, AlertSeverity, float]:
        cfg = self.rules.RULE_AFTER_HOURS_ACTIVITY
        if not cfg.enabled:
            return RuleEvaluation(triggered=False, rule_id="RULE_AFTER_HOURS_ACTIVITY"), cfg.severity, cfg.cooldown_sec

        if event.primary_class not in cfg.target_classes:
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_AFTER_HOURS_ACTIVITY",
                    rule_version=self.rules.version,
                    reason=f"Object class '{event.primary_class}' excluded from after-hours rule.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        if not self._qualifying_observations(observations, require_high_conf_visual=True):
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_AFTER_HOURS_ACTIVITY",
                    rule_version=self.rules.version,
                    reason="Only low-confidence visual candidate detections observed; alert suppressed conservatively.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        wall_ts = event.dna.temporal.start_utc or event.dna.temporal.end_utc
        lighting_vals = {
            str(o.attributes.get("lighting", "")).lower()
            for o in observations
            if o.attributes.get("lighting")
        }
        explicit_night_lighting = bool(
            lighting_vals & {"night", "nighttime", "dark", "darkness"}
        )

        if wall_ts is not None:
            in_window = is_within_after_hours(
                wall_ts, cfg.after_hours_start, cfg.after_hours_end
            )
            reason = (
                f"Confirmed timestamp {wall_ts.strftime('%H:%M:%S')} falls within after-hours window "
                f"[{cfg.after_hours_start}, {cfg.after_hours_end})."
                if in_window
                else f"Confirmed timestamp {wall_ts.strftime('%H:%M:%S')} is outside after-hours window."
            )
            return (
                RuleEvaluation(
                    triggered=in_window,
                    rule_id="RULE_AFTER_HOURS_ACTIVITY",
                    rule_version=self.rules.version,
                    thresholds={
                        "after_hours_start": cfg.after_hours_start,
                        "after_hours_end": cfg.after_hours_end,
                    },
                    observed={
                        "wall_clock_utc": wall_ts.isoformat(),
                        "time_evidence_source": "wall_clock_utc",
                    },
                    reason=reason,
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        if cfg.allow_explicit_night_lighting and explicit_night_lighting:
            return (
                RuleEvaluation(
                    triggered=True,
                    rule_id="RULE_AFTER_HOURS_ACTIVITY",
                    rule_version=self.rules.version,
                    thresholds={
                        "after_hours_start": cfg.after_hours_start,
                        "after_hours_end": cfg.after_hours_end,
                    },
                    observed={
                        "lighting_evidence": sorted(lighting_vals),
                        "time_evidence_source": "explicit_night_lighting_metadata",
                    },
                    reason=(
                        "Explicit nighttime/low-light description observed without wall-clock timestamp; "
                        "flagged as after-hours activity with time uncertainty noted."
                    ),
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        return (
            RuleEvaluation(
                triggered=False,
                rule_id="RULE_AFTER_HOURS_ACTIVITY",
                rule_version=self.rules.version,
                thresholds={
                    "after_hours_start": cfg.after_hours_start,
                    "after_hours_end": cfg.after_hours_end,
                },
                observed={"wall_clock_utc": None, "lighting": sorted(lighting_vals)},
                reason="Missing confirmed wall-clock timestamp and no nighttime lighting evidence; skipped conservatively.",
            ),
            cfg.severity,
            cfg.cooldown_sec,
        )

    def _evaluate_repeat_entry(
        self,
        event: SecurityEvent,
        observations: list[UnifiedObservation],
        zone: ZoneResolution,
        entity_results: list[EntityResolutionResult],
    ) -> tuple[RuleEvaluation, AlertSeverity, float]:
        cfg = self.rules.RULE_REPEAT_ENTRY
        if not cfg.enabled:
            return RuleEvaluation(triggered=False, rule_id="RULE_REPEAT_ENTRY"), cfg.severity, cfg.cooldown_sec

        if zone.location_certainty == "missing":
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_REPEAT_ENTRY",
                    rule_version=self.rules.version,
                    reason="Skipped conservatively: zone location is missing/unassigned.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        if not zone.policy.repeat_entry:
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_REPEAT_ENTRY",
                    rule_version=self.rules.version,
                    reason=f"Zone '{zone.zone_id}' policy sets repeat_entry=False; repeat-entry rule skipped.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        if zone.restriction_level not in cfg.monitored_levels:
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_REPEAT_ENTRY",
                    rule_version=self.rules.version,
                    reason=f"Zone '{zone.zone_id}' has restriction_level='{zone.restriction_level}', excluded from repeat-entry monitoring.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        if not self._qualifying_observations(observations, require_high_conf_visual=True):
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_REPEAT_ENTRY",
                    rule_version=self.rules.version,
                    reason="Only low-confidence visual candidate detections observed; repeat-entry alert suppressed.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        if event.primary_class == "person" or event.primary_class not in cfg.target_classes:
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_REPEAT_ENTRY",
                    rule_version=self.rules.version,
                    reason=f"Object class '{event.primary_class}' excluded from repeat-entry rule.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        threshold = round(cfg.min_identity_confidence, 4)
        qualifying = [
            er
            for er in entity_results
            if er.entity.object_label == event.primary_class
            and er.entity.visit_count >= cfg.min_distinct_visits
            and round(er.appearance.identity_confidence, 4) >= threshold
        ]

        if not qualifying:
            max_visits = max((er.entity.visit_count for er in entity_results), default=0)
            return (
                RuleEvaluation(
                    triggered=False,
                    rule_id="RULE_REPEAT_ENTRY",
                    rule_version=self.rules.version,
                    thresholds={
                        "min_distinct_visits": cfg.min_distinct_visits,
                        "min_identity_confidence": cfg.min_identity_confidence,
                    },
                    observed={"max_visit_count": max_visits},
                    reason=f"Distinct visit count ({max_visits}) < threshold ({cfg.min_distinct_visits}) or insufficient identity confidence.",
                ),
                cfg.severity,
                cfg.cooldown_sec,
            )

        best = max(qualifying, key=lambda er: (er.entity.visit_count, er.appearance.identity_confidence))
        ent = best.entity
        reason = (
            f"Entity '{ent.entity_id}' ({ent.object_label}) recorded {ent.visit_count} distinct visits "
            f"across patrol(s) {ent.patrol_ids} (match_kind='{best.appearance.match_kind}', "
            f"identity_confidence={best.appearance.identity_confidence:.2f}; physical identity unverified)."
        )
        return (
            RuleEvaluation(
                triggered=True,
                rule_id="RULE_REPEAT_ENTRY",
                rule_version=self.rules.version,
                thresholds={
                    "min_distinct_visits": cfg.min_distinct_visits,
                    "min_identity_confidence": cfg.min_identity_confidence,
                },
                observed={
                    "entity_id": ent.entity_id,
                    "visit_count": ent.visit_count,
                    "patrol_ids": ent.patrol_ids,
                    "match_kind": best.appearance.match_kind,
                    "identity_confidence": best.appearance.identity_confidence,
                    "is_identity_verified": False,
                },
                reason=reason,
            ),
            cfg.severity,
            cfg.cooldown_sec,
        )

    def evaluate_event_rules(
        self,
        event: SecurityEvent,
        observations: list[UnifiedObservation],
        zone: ZoneResolution,
        entity_results: list[EntityResolutionResult],
    ) -> list[tuple[RuleEvaluation, AlertSeverity, float]]:
        """Evaluate all deterministic rules without writing to DB yet."""
        return [
            self._evaluate_restricted_zone(event, observations, zone),
            self._evaluate_loitering(event, observations, zone),
            self._evaluate_after_hours(event, observations),
            self._evaluate_repeat_entry(event, observations, zone, entity_results),
        ]

    def process_alerts_for_event(
        self,
        event: SecurityEvent,
        observations: list[UnifiedObservation],
        zone: ZoneResolution,
        entity_results: list[EntityResolutionResult],
        evaluated_rules: Optional[list[tuple[RuleEvaluation, AlertSeverity, float]]] = None,
    ) -> AlertEvaluationOutcome:
        """Persist new alerts or suppress duplicates under active cooldowns."""
        results = evaluated_rules or self.evaluate_event_rules(
            event, observations, zone, entity_results
        )
        outcome = AlertEvaluationOutcome()
        subject_key = self._subject_key(event, entity_results)
        obs_ids = [o.observation_id for o in observations]
        frame_ids = list(dict.fromkeys(o.frame_id for o in observations))
        uncertainty_notes = list(
            dict.fromkeys(
                [note for o in observations for note in o.uncertainty_notes]
                + zone.uncertainty_notes
                + event.degradation_flags
            )
        )

        consolidate_night = bool(
            self.rules.RULE_LOITERING.night_loiter_policy.consolidate_after_hours_alert
            and any(
                reval.triggered
                and reval.rule_id == "RULE_LOITERING"
                and reval.observed.get("policy") == "main_gate_night_loiter"
                for reval, _, _ in results
            )
        )
        after_hours_eval = next(
            (reval for reval, _, _ in results if reval.triggered and reval.rule_id == "RULE_AFTER_HOURS_ACTIVITY"),
            None,
        )

        for rule_eval, severity, cooldown_sec in results:
            outcome.evaluations.append(rule_eval)
            if not rule_eval.triggered:
                continue
            outcome.triggered_rules.append(rule_eval)

            if consolidate_night and rule_eval.rule_id == "RULE_AFTER_HOURS_ACTIVITY":
                continue

            if self.enable_dedup and self.replay_canonical_run_id is not None:
                canonical_match = self._find_canonical_replay_alert(
                    rule_eval.rule_id, zone.zone_id
                )
                if canonical_match is not None:
                    replay_key = (event.event_id, canonical_match.alert_id)
                    if replay_key not in self._replay_suppressed_keys:
                        self._replay_suppressed_keys.add(replay_key)
                        updated_canonical = self.repo.increment_alert_suppression(
                            canonical_match.alert_id,
                            new_cooldown_until_ts=None,
                            additional_observation_ids=None,
                            additional_frame_ids=None,
                            latest_timestamp_sec=None,
                        )
                        outcome.suppressed_alert_ids.append(updated_canonical.alert_id)
                    continue

            is_consolidated_night_loiter = bool(
                consolidate_night
                and rule_eval.rule_id == "RULE_LOITERING"
                and rule_eval.observed.get("policy") == "main_gate_night_loiter"
            )
            rule_trace_extra: dict[str, Any] = {}
            explanation_text = rule_eval.reason
            if is_consolidated_night_loiter and after_hours_eval is not None:
                rule_trace_extra["supporting_rules"] = ["RULE_AFTER_HOURS_ACTIVITY"]
                rule_trace_extra["supporting_after_hours_reason"] = after_hours_eval.reason
                explanation_text = f"{rule_eval.reason} Supporting evidence: {after_hours_eval.reason}"

            ev_rule_key = (event.event_id, rule_eval.rule_id)
            cooldown_key = (event.run_id, rule_eval.rule_id, zone.zone_id, subject_key)
            existing_alert = self._event_rule_alerts.get(ev_rule_key) or self._active_by_key.get(
                cooldown_key
            )

            # Consolidate any prior RULE_AFTER_HOURS_ACTIVITY alert for the same event when main-gate night loiter fires
            if is_consolidated_night_loiter and existing_alert is None:
                prior_ah = self._event_rule_alerts.get((event.event_id, "RULE_AFTER_HOURS_ACTIVITY"))
                if prior_ah is None:
                    db_ah = self.repo.list_alerts(
                        run_id=event.run_id,
                        event_id=event.event_id,
                        rule_id="RULE_AFTER_HOURS_ACTIVITY",
                        limit=5,
                    )
                    prior_ah = db_ah[0] if db_ah else None
                if prior_ah is not None:
                    merged_trace = {
                        **prior_ah.rule_trace,
                        "rule_id": rule_eval.rule_id,
                        "rule_version": rule_eval.rule_version,
                        "trigger_timestamp_sec": event.end_ts_sec,
                        "event_id": event.event_id,
                        "run_id": event.run_id,
                        "zone_id": zone.zone_id,
                        "zone_label": zone.zone_label,
                        "restriction_level": zone.restriction_level,
                        "subject_key": subject_key,
                        "observation_ids": obs_ids,
                        "frame_ids": frame_ids,
                        "thresholds": rule_eval.thresholds,
                        "observed": rule_eval.observed,
                        "explanation": explanation_text,
                        "evidence_quality": event.evidence_quality,
                        "uncertainty_notes": uncertainty_notes,
                        "cooldown_sec": cooldown_sec,
                        **rule_trace_extra,
                    }
                    promoted = self.repo.promote_alert(
                        prior_ah.alert_id,
                        rule_id="RULE_LOITERING",
                        severity=severity,
                        cooldown_until_ts=round(event.end_ts_sec + cooldown_sec, 6),
                        rule_trace=merged_trace,
                    )
                    self._event_rule_alerts.pop((event.event_id, "RULE_AFTER_HOURS_ACTIVITY"), None)
                    self._active_by_key.pop(
                        (event.run_id, "RULE_AFTER_HOURS_ACTIVITY", zone.zone_id, subject_key),
                        None,
                    )
                    self._event_rule_alerts[ev_rule_key] = promoted
                    self._active_by_key[cooldown_key] = promoted
                    outcome.alerts_created.append(promoted)
                    continue

            # Check DB if not cached (e.g. engine re-instantiated across calls)
            if existing_alert is None:
                prior = self.repo.list_alerts(
                    run_id=event.run_id,
                    rule_id=rule_eval.rule_id,
                    limit=20,
                )
                for p in prior:
                    if p.event_id == event.event_id or (
                        p.rule_trace.get("zone_id") == zone.zone_id
                        and p.rule_trace.get("subject_key") == subject_key
                        and p.cooldown_until_ts is not None
                        and event.end_ts_sec <= p.cooldown_until_ts
                    ):
                        existing_alert = p
                        break

            if self.enable_dedup and existing_alert is not None:
                same_event = existing_alert.event_id == event.event_id
                in_cooldown = (
                    existing_alert.cooldown_until_ts is not None
                    and event.end_ts_sec <= existing_alert.cooldown_until_ts
                )
                if same_event or in_cooldown:
                    updated_alert = self.repo.increment_alert_suppression(
                        existing_alert.alert_id,
                        new_cooldown_until_ts=max(
                            existing_alert.cooldown_until_ts or 0.0,
                            event.end_ts_sec + cooldown_sec,
                        ),
                        additional_observation_ids=obs_ids,
                        additional_frame_ids=frame_ids,
                        latest_timestamp_sec=event.end_ts_sec,
                    )
                    self._event_rule_alerts[ev_rule_key] = updated_alert
                    self._active_by_key[cooldown_key] = updated_alert
                    outcome.suppressed_alert_ids.append(updated_alert.alert_id)
                    continue

            alert_id = self._next_alert_id(event.run_id)
            alert = Alert(
                alert_id=alert_id,
                event_id=event.event_id,
                run_id=event.run_id,
                rule_id=rule_eval.rule_id,
                severity=severity,
                status="active",
                suppressed_count=0,
                cooldown_until_ts=round(event.end_ts_sec + cooldown_sec, 6),
                rule_trace={
                    "rule_id": rule_eval.rule_id,
                    "rule_version": rule_eval.rule_version,
                    "trigger_timestamp_sec": event.end_ts_sec,
                    "event_id": event.event_id,
                    "run_id": event.run_id,
                    "zone_id": zone.zone_id,
                    "zone_label": zone.zone_label,
                    "restriction_level": zone.restriction_level,
                    "subject_key": subject_key,
                    "observation_ids": obs_ids,
                    "frame_ids": frame_ids,
                    "thresholds": rule_eval.thresholds,
                    "observed": rule_eval.observed,
                    "explanation": explanation_text,
                    "evidence_quality": event.evidence_quality,
                    "uncertainty_notes": uncertainty_notes,
                    "cooldown_sec": cooldown_sec,
                    **rule_trace_extra,
                },
            )
            saved_alert = self.repo.create_alert(alert)
            self._event_rule_alerts[ev_rule_key] = saved_alert
            self._active_by_key[cooldown_key] = saved_alert
            outcome.alerts_created.append(saved_alert)

        return outcome
