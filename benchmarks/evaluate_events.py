"""Deterministic event and alert evaluation harness against labeled ground-truth scenarios."""

from __future__ import annotations

import csv
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

from backend.app.alerts.engine import AlertEngine, RulesRegistry
from backend.app.config import PROJECT_ROOT
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.event_engine.entity_tracker import EntityTracker
from backend.app.event_engine.zone_manager import ZoneManager
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.text_perceiver import (
    TextScenario,
    TextScenarioFrame,
    ingest_text_scenario,
    load_text_scenario,
)
from backend.app.schemas import (
    Alert,
    Frame,
    NormalizedBBox,
    PatrolRun,
    SecurityEvent,
    TelemetrySample,
    UnifiedObservation,
)
from benchmarks.ground_truth import (
    DEFAULT_DATASET_PATH,
    GroundTruthDataset,
    ScenarioGroundTruth,
    load_ground_truth_dataset,
    save_ground_truth_dataset,
)

RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"
TARGET_RULES: tuple[str, ...] = (
    "RULE_RESTRICTED_ZONE_ENTRY",
    "RULE_LOITERING",
    "RULE_AFTER_HOURS_ACTIVITY",
    "RULE_REPEAT_ENTRY",
)


class RuleMetrics(BaseModel):
    """Precision/Recall/F1 summary for a single rule or aggregate."""

    label: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    duplicate_emissions_detected: int = 0


class ScenarioEvaluationOutcome(BaseModel):
    """Per-scenario comparison between ground truth and system predictions."""

    eval_id: str
    title: str
    categories: list[str]
    target_run_id: str
    expected_alert_keys: list[str]
    predicted_unique_alert_keys: list[str]
    raw_predicted_alert_count: int
    duplicate_emission_count: int
    tp: int
    fp: int
    fn: int
    false_positives: list[str] = Field(default_factory=list)
    false_negatives: list[str] = Field(default_factory=list)
    predicted_event_types: list[str] = Field(default_factory=list)
    event_type_recall: float = 1.0
    source_frame_coverage: float = 1.0
    temporal_overlap_ok: bool = True
    duplicate_suppression_ok: bool = True
    uncertainty_preserved_ok: bool = True
    degradation_flags_observed: list[str] = Field(default_factory=list)
    telemetry_quality_observed: list[str] = Field(default_factory=list)
    processing_latency_ms: float = 0.0
    trigger_delay_sec: Optional[float] = None
    notes: str = ""


class EventEvaluationReport(BaseModel):
    """Complete Milestone 9 event and alert evaluation summary."""

    dataset_version: str
    matching_criteria: str
    duplicate_handling_policy: str
    total_scenarios: int
    mean_processing_latency_ms: float = 0.0
    mean_trigger_delay_sec: Optional[float] = None
    overall: RuleMetrics
    per_rule: list[RuleMetrics]
    scenarios: list[ScenarioEvaluationOutcome]


def compute_prf(label: str, tp: int, fp: int, fn: int, dup_emissions: int = 0) -> RuleMetrics:
    """Compute exact precision, recall, and F1; return None (undefined) when denominator is 0."""
    precision: Optional[float] = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall: Optional[float] = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0.0:
        f1: Optional[float] = round((2.0 * precision * recall) / (precision + recall), 4)
    else:
        f1 = None
    return RuleMetrics(
        label=label,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        duplicate_emissions_detected=dup_emissions,
    )


def _build_matching_telemetry(run_id: str, frames_spec: list[Any]) -> list[TelemetrySample]:
    return [
        TelemetrySample(
            run_id=run_id,
            timestamp_sec=float(f.timestamp_sec),
            lat=12.9716 + 0.0001 * i,
            lon=77.5946 + 0.0001 * i,
            alt_m=30.0,
            heading_deg=90.0,
            speed_mps=1.2,
            camera_zone_hint=getattr(f, "zone_id", None),
            data_origin="simulated_telemetry",
        )
        for i, f in enumerate(frames_spec)
    ]


def _ingest_inline_frames(
    repo: EventMemoryRepository,
    run_id: str,
    frames_spec: list[Any],
    *,
    include_telemetry: bool,
    stale_telemetry_gap: bool = False,
) -> list[UnifiedObservation]:
    """Ingest inline text or synthetic visual frames cleanly into SQLite."""
    has_visual = any(f.source_mode == "visual_synthetic" for f in frames_spec)
    if not has_visual:
        scen = TextScenario(
            scenario_id=run_id,
            title=run_id,
            category="eval_inline",
            description="Inline evaluation scenario",
            fps_simulated=1.0,
            frames=[
                TextScenarioFrame(
                    frame_index=f.frame_index,
                    timestamp_sec=f.timestamp_sec,
                    wall_ts_utc=datetime.fromisoformat(f.wall_ts_utc.replace("Z", "+00:00"))
                    if f.wall_ts_utc
                    else None,
                    zone_id=f.zone_id,
                    description=f.description,
                )
                for f in frames_spec
            ],
        )
        if stale_telemetry_gap:
            tel: Optional[list[TelemetrySample]] = [
                TelemetrySample(
                    run_id=run_id,
                    timestamp_sec=0.0,
                    lat=12.9716,
                    lon=77.5946,
                    alt_m=30.0,
                    heading_deg=90.0,
                    speed_mps=1.0,
                    camera_zone_hint=frames_spec[0].zone_id if frames_spec else None,
                    data_origin="simulated_telemetry",
                )
            ]
        else:
            tel = _build_matching_telemetry(run_id, scen.frames) if include_telemetry else None
        res = ingest_text_scenario(repo, scen, run_id=run_id, telemetry_samples=tel)
        return res.observations

    # Visual synthetic stream preserving strict visual schema provenance
    repo.create_patrol_run(
        PatrolRun(
            run_id=run_id,
            video_path=f"synthetic_visual://{run_id}",
            video_origin="synthetic_scenario",
            telemetry_origin="simulated_telemetry" if include_telemetry else "none",
            fps_source=1.0,
            fps_analyzed=1.0,
            status="completed",
        )
    )
    observations: list[UnifiedObservation] = []
    frames: list[Frame] = []
    for fspec in frames_spec:
        fid = f"{run_id}_f{fspec.frame_index:05d}"
        wall_dt = (
            datetime.fromisoformat(fspec.wall_ts_utc.replace("Z", "+00:00"))
            if fspec.wall_ts_utc
            else None
        )
        tel_id: Optional[int] = None
        tel_qual = "missing"
        if include_telemetry:
            samples = repo.add_telemetry_samples(
                [
                    TelemetrySample(
                        run_id=run_id,
                        timestamp_sec=fspec.timestamp_sec,
                        lat=12.9716,
                        lon=77.5946,
                        alt_m=28.0,
                        heading_deg=90.0,
                        speed_mps=0.5,
                        camera_zone_hint=fspec.zone_id,
                        data_origin="simulated_telemetry",
                    )
                ]
            )
            tel_id = samples[0].sample_id
            tel_qual = "matched"

        frames.append(
            Frame(
                frame_id=fid,
                run_id=run_id,
                frame_index=fspec.frame_index,
                timestamp_sec=fspec.timestamp_sec,
                wall_ts_utc=wall_dt,
                telemetry_sample_id=tel_id,
                telemetry_quality=tel_qual,  # type: ignore[arg-type]
            )
        )
        bbox = (
            NormalizedBBox(
                x1=fspec.bbox[0],
                y1=fspec.bbox[1],
                x2=fspec.bbox[2],
                y2=fspec.bbox[3],
            )
            if fspec.bbox and len(fspec.bbox) == 4
            else None
        )
        conf = fspec.confidence if fspec.confidence is not None else 0.9
        observations.append(
            UnifiedObservation(
                observation_id=f"obs_{fid}_v0",
                run_id=run_id,
                frame_id=fid,
                timestamp_sec=fspec.timestamp_sec,
                source_type="visual",
                object_label=fspec.object_label or "person",
                bbox=bbox,
                confidence=conf,
                confidence_tier="high" if conf >= 0.45 else "low_confidence_candidate",
                tracker_id=fspec.tracker_id,
                description=fspec.description,
                zone_id=fspec.zone_id,
            )
        )
    for fr in frames:
        repo.create_frame(fr)
    repo.add_observations(observations)
    return observations


def _alert_match_key(rule_id: str, zone_id: str, obj_class: Optional[str]) -> str:
    return f"{rule_id}|{zone_id}|{obj_class or '*'}"


def evaluate_ground_truth_dataset(
    dataset: Optional[GroundTruthDataset] = None,
    *,
    scenarios_dir: Path = PROJECT_ROOT / "data" / "simulated" / "scenarios",
    zone_manager: Optional[ZoneManager] = None,
    rules: Optional[RulesRegistry] = None,
    entity_tracker_factory: Optional[Callable[[EventMemoryRepository], EntityTracker]] = None,
    enable_alert_dedup: bool = True,
) -> EventEvaluationReport:
    """Run every scenario in isolation and compute TP/FP/FN/Precision/Recall/F1 metrics."""
    ds = dataset or load_ground_truth_dataset()
    active_zm = zone_manager or ZoneManager.from_yaml(PROJECT_ROOT / "backend" / "config" / "zones.yaml")
    active_rules = rules or RulesRegistry.from_yaml(PROJECT_ROOT / "backend" / "config" / "rules.yaml")

    rule_counts: dict[str, dict[str, int]] = {
        r: {"tp": 0, "fp": 0, "fn": 0, "dup": 0} for r in TARGET_RULES
    }
    scenario_outcomes: list[ScenarioEvaluationOutcome] = []

    for scen_gt in ds.scenarios:
        with tempfile.TemporaryDirectory() as tmp_dir:
            repo = EventMemoryRepository(Path(tmp_dir) / f"{scen_gt.eval_id}.db")
            alert_engine = AlertEngine(repo, rules=active_rules, enable_dedup=enable_alert_dedup)
            ent_tracker = (
                entity_tracker_factory(repo)
                if entity_tracker_factory is not None
                else EntityTracker(repo)
            )
            correlator = TemporalEventCorrelator(
                repo,
                zone_manager=active_zm,
                entity_tracker=ent_tracker,
                alert_engine=alert_engine,
            )

            # Ingest prior patrols when evaluating cross-patrol history
            for idx, prior_fname in enumerate(scen_gt.prior_scenario_files):
                prior_rid = f"{scen_gt.eval_id}_prior_{idx}"
                prior_scen = load_text_scenario(scenarios_dir / prior_fname)
                prior_tel = (
                    _build_matching_telemetry(prior_rid, prior_scen.frames)
                    if scen_gt.include_telemetry
                    else None
                )
                prior_ing = ingest_text_scenario(
                    repo,
                    prior_scen,
                    run_id=prior_rid,
                    telemetry_samples=prior_tel,
                )
                correlator.process_observations(prior_ing.observations)

            if scen_gt.prior_inline_frames:
                prior_obs = _ingest_inline_frames(
                    repo,
                    f"{scen_gt.eval_id}_prior_inline",
                    scen_gt.prior_inline_frames,
                    include_telemetry=scen_gt.include_telemetry,
                )
                correlator.process_observations(prior_obs)

            target_run_id = f"eval_{scen_gt.eval_id}"
            if scen_gt.scenario_file:
                target_scen = load_text_scenario(scenarios_dir / scen_gt.scenario_file)
                if getattr(target_scen, "telemetry_samples", None):
                    target_tel = None  # ingest_text_scenario reads YAML embedded telemetry
                elif scen_gt.include_telemetry:
                    target_tel = _build_matching_telemetry(target_run_id, target_scen.frames)
                else:
                    target_tel = None
                exact_tol = getattr(target_scen, "telemetry_exact_match_tolerance_sec", None) or 0.5
                max_tol = getattr(target_scen, "telemetry_max_sync_delta_sec", None) or 2.0
                stale_tol = getattr(target_scen, "telemetry_stale_tolerance_sec", None)
                correlator.exact_match_tolerance_sec = exact_tol
                correlator.max_sync_delta_sec = max_tol
                correlator.stale_tolerance_sec = stale_tol
                target_ing = ingest_text_scenario(
                    repo,
                    target_scen,
                    run_id=target_run_id,
                    telemetry_samples=target_tel,
                    exact_match_tolerance_sec=exact_tol,
                    max_sync_delta_sec=max_tol,
                    stale_tolerance_sec=stale_tol,
                )
                target_obs = target_ing.observations
            else:
                target_obs = _ingest_inline_frames(
                    repo,
                    target_run_id,
                    scen_gt.inline_frames,
                    include_telemetry=scen_gt.include_telemetry,
                    stale_telemetry_gap=scen_gt.stale_telemetry_gap,
                )

            t_proc0 = time.perf_counter()
            correlator.process_observations(target_obs)
            processing_latency_ms = round((time.perf_counter() - t_proc0) * 1000.0, 3)
            events = repo.list_events(run_id=target_run_id, limit=500)
            alerts = repo.list_alerts(run_id=target_run_id, limit=500)

            events_by_id: dict[str, SecurityEvent] = {e.event_id: e for e in events}
            frames = repo.list_frames(target_run_id)
            frame_idx_by_id = {f.frame_id: f.frame_index for f in frames}

            # Deduplicate predicted alerts by (rule_id, zone_id, primary_class)
            unique_preds: dict[str, Alert] = {}
            duplicate_fp_keys: list[str] = []
            for alert in alerts:
                evt = events_by_id.get(alert.event_id)
                zone_id = str(alert.rule_trace.get("zone_id") or (evt.zone_id if evt else "unknown"))
                obj_cls = evt.primary_class if evt else None
                key = _alert_match_key(alert.rule_id, zone_id, obj_cls)
                if key in unique_preds:
                    duplicate_fp_keys.append(key)
                    if alert.rule_id in rule_counts:
                        rule_counts[alert.rule_id]["dup"] += 1
                        rule_counts[alert.rule_id]["fp"] += 1
                else:
                    unique_preds[key] = alert

            expected_keys = [
                _alert_match_key(exp.rule_id, exp.zone_id, exp.expected_object_class)
                for exp in scen_gt.expected_alerts
            ]

            matched_pred_keys: set[str] = set()
            tp_count = 0
            fn_list: list[str] = []
            dup_supp_ok = len(duplicate_fp_keys) == 0
            temporal_overlap_ok = True

            for exp in scen_gt.expected_alerts:
                exp_key = _alert_match_key(exp.rule_id, exp.zone_id, exp.expected_object_class)
                matched_alert: Optional[Alert] = None
                if exp_key in unique_preds:
                    matched_alert = unique_preds[exp_key]
                    matched_pred_keys.add(exp_key)
                elif exp.expected_object_class is None:
                    # Wildcard class match on (rule_id, zone_id)
                    prefix = f"{exp.rule_id}|{exp.zone_id}|"
                    for pk, pa in unique_preds.items():
                        if pk.startswith(prefix) and pk not in matched_pred_keys:
                            matched_alert = pa
                            matched_pred_keys.add(pk)
                            break

                if matched_alert is not None and matched_alert.severity == exp.severity:
                    linked_evt = events_by_id.get(matched_alert.event_id)
                    trig_ts = matched_alert.rule_trace.get("trigger_timestamp_sec")
                    if linked_evt is not None and isinstance(trig_ts, (int, float)):
                        if not (linked_evt.start_ts_sec <= float(trig_ts) <= linked_evt.end_ts_sec):
                            temporal_overlap_ok = False
                    if exp.expected_frame_indices and linked_evt is not None:
                        linked_indices = {
                            frame_idx_by_id[fid]
                            for fid in linked_evt.dna.source_frame_ids
                            if fid in frame_idx_by_id
                        }
                        if not (set(exp.expected_frame_indices) & linked_indices):
                            temporal_overlap_ok = False

                    tp_count += 1
                    if exp.rule_id in rule_counts:
                        rule_counts[exp.rule_id]["tp"] += 1
                    if exp.expect_duplicate_suppression:
                        if matched_alert.suppressed_count < exp.min_suppressed_duplicates:
                            dup_supp_ok = False
                else:
                    fn_list.append(exp_key)
                    if exp.rule_id in rule_counts:
                        rule_counts[exp.rule_id]["fn"] += 1

            fp_list = [pk for pk in unique_preds if pk not in matched_pred_keys]
            for pk in fp_list:
                rid = pk.split("|", 1)[0]
                if rid in rule_counts:
                    rule_counts[rid]["fp"] += 1
            fp_list.extend([f"{k} (duplicate_emission)" for k in duplicate_fp_keys])

            # Check event types & frame provenance coverage
            pred_event_types = sorted({e.dna.event_type for e in events})
            if scen_gt.expected_event_types:
                matched_etypes = sum(1 for t in scen_gt.expected_event_types if t in pred_event_types)
                event_type_recall = round(matched_etypes / len(scen_gt.expected_event_types), 4)
            else:
                event_type_recall = 1.0

            observed_frame_indices = {
                frame_idx_by_id[fid]
                for evt in events
                for fid in evt.dna.source_frame_ids
                if fid in frame_idx_by_id
            }
            if scen_gt.expected_source_frame_indices:
                matched_frames = sum(
                    1 for idx in scen_gt.expected_source_frame_indices if idx in observed_frame_indices
                )
                frame_cov = round(matched_frames / len(scen_gt.expected_source_frame_indices), 4)
            else:
                frame_cov = 1.0

            # Uncertainty / non-confirmed identity check
            uncertainty_ok = True
            if scen_gt.require_unverified_entity_flag:
                cand_matches = [
                    cm
                    for evt in events
                    for cm in evt.dna.candidate_matches
                ]
                if not cand_matches or any(cm.is_identity_verified for cm in cand_matches):
                    uncertainty_ok = False
                entities = repo.list_entities(limit=200)
                if any(ent.identity_status == "confirmed_track_identity" for ent in entities):
                    # Text/cross-patrol repeat scenario must never escalate to confirmed_track_identity
                    uncertainty_ok = False

            degradation_flags = sorted({flag for evt in events for flag in evt.degradation_flags})
            tel_qualities = sorted({f.telemetry_quality for f in frames})

            first_obs_ts = min((o.timestamp_sec for o in target_obs), default=None)
            alert_trig_ts = [
                float(a.rule_trace["trigger_timestamp_sec"])
                for a in alerts
                if isinstance(a.rule_trace.get("trigger_timestamp_sec"), (int, float))
            ]
            trigger_delay_sec: Optional[float] = (
                round(max(0.0, min(alert_trig_ts) - first_obs_ts), 4)
                if (first_obs_ts is not None and alert_trig_ts)
                else None
            )

            scenario_outcomes.append(
                ScenarioEvaluationOutcome(
                    eval_id=scen_gt.eval_id,
                    title=scen_gt.title,
                    categories=list(scen_gt.categories),
                    target_run_id=target_run_id,
                    expected_alert_keys=expected_keys,
                    predicted_unique_alert_keys=sorted(unique_preds.keys()),
                    raw_predicted_alert_count=len(alerts),
                    duplicate_emission_count=len(duplicate_fp_keys),
                    tp=tp_count,
                    fp=len(fp_list),
                    fn=len(fn_list),
                    false_positives=fp_list,
                    false_negatives=fn_list,
                    predicted_event_types=pred_event_types,
                    event_type_recall=event_type_recall,
                    source_frame_coverage=frame_cov,
                    temporal_overlap_ok=temporal_overlap_ok,
                    duplicate_suppression_ok=dup_supp_ok,
                    uncertainty_preserved_ok=uncertainty_ok,
                    degradation_flags_observed=degradation_flags,
                    telemetry_quality_observed=tel_qualities,
                    processing_latency_ms=processing_latency_ms,
                    trigger_delay_sec=trigger_delay_sec,
                    notes=scen_gt.notes,
                )
            )

    per_rule = [
        compute_prf(
            rule_id,
            rule_counts[rule_id]["tp"],
            rule_counts[rule_id]["fp"],
            rule_counts[rule_id]["fn"],
            rule_counts[rule_id]["dup"],
        )
        for rule_id in TARGET_RULES
    ]
    total_tp = sum(s.tp for s in scenario_outcomes)
    total_fp = sum(s.fp for s in scenario_outcomes)
    total_fn = sum(s.fn for s in scenario_outcomes)
    total_dups = sum(s.duplicate_emission_count for s in scenario_outcomes)
    overall = compute_prf("OVERALL", total_tp, total_fp, total_fn, total_dups)
    mean_proc_ms = round(
        sum(s.processing_latency_ms for s in scenario_outcomes) / max(1, len(scenario_outcomes)),
        3,
    )
    trigger_delays = [s.trigger_delay_sec for s in scenario_outcomes if s.trigger_delay_sec is not None]
    mean_trig_delay = (
        round(sum(trigger_delays) / len(trigger_delays), 4) if trigger_delays else None
    )

    return EventEvaluationReport(
        dataset_version=ds.dataset_version,
        matching_criteria=(
            "Patrol-scoped 1-to-1 match on (rule_id, zone_id, object_class), exact severity, "
            "trigger timestamp overlap with parent SecurityEvent [start_ts_sec, end_ts_sec], "
            "and supporting frame index overlap against unique deduplicated alerts."
        ),
        duplicate_handling_policy=(
            "Predicted alerts are deduplicated by (rule_id, zone_id, object_class) before scoring TP; "
            "additional un-suppressed alerts sharing an identical key are penalized as duplicate_emission FP."
        ),
        total_scenarios=len(scenario_outcomes),
        mean_processing_latency_ms=mean_proc_ms,
        mean_trigger_delay_sec=mean_trig_delay,
        overall=overall,
        per_rule=per_rule,
        scenarios=scenario_outcomes,
    )


def save_event_evaluation_results(
    report: EventEvaluationReport,
    output_dir: Path = RESULTS_DIR,
) -> dict[str, Path]:
    """Write JSON and CSV artifacts cleanly to benchmarks/results/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "event_evaluation.json"
    rules_csv = output_dir / "event_evaluation_rules.csv"
    scenarios_csv = output_dir / "event_evaluation_scenarios.csv"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    with rules_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "label",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
                "duplicate_emissions_detected",
            ],
        )
        writer.writeheader()
        for rm in [*report.per_rule, report.overall]:
            row = rm.model_dump()
            for key in ("precision", "recall", "f1"):
                if row[key] is None:
                    row[key] = "undefined"
            writer.writerow(row)

    with scenarios_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "eval_id",
                "categories",
                "tp",
                "fp",
                "fn",
                "expected_alerts",
                "predicted_alerts",
                "raw_alert_count",
                "processing_latency_ms",
                "trigger_delay_sec",
                "event_type_recall",
                "source_frame_coverage",
                "duplicate_suppression_ok",
                "uncertainty_preserved_ok",
                "false_positives",
                "false_negatives",
            ],
        )
        writer.writeheader()
        for s in report.scenarios:
            writer.writerow(
                {
                    "eval_id": s.eval_id,
                    "categories": ";".join(s.categories),
                    "tp": s.tp,
                    "fp": s.fp,
                    "fn": s.fn,
                    "expected_alerts": ";".join(s.expected_alert_keys),
                    "predicted_alerts": ";".join(s.predicted_unique_alert_keys),
                    "raw_alert_count": s.raw_predicted_alert_count,
                    "processing_latency_ms": s.processing_latency_ms,
                    "trigger_delay_sec": s.trigger_delay_sec if s.trigger_delay_sec is not None else "",
                    "event_type_recall": s.event_type_recall,
                    "source_frame_coverage": s.source_frame_coverage,
                    "duplicate_suppression_ok": s.duplicate_suppression_ok,
                    "uncertainty_preserved_ok": s.uncertainty_preserved_ok,
                    "false_positives": ";".join(s.false_positives),
                    "false_negatives": ";".join(s.false_negatives),
                }
            )

    return {
        "json": json_path,
        "rules_csv": rules_csv,
        "scenarios_csv": scenarios_csv,
    }


def _fmt_metric(v: Optional[float]) -> str:
    return f"{v:.4f}" if v is not None else "undefined"


if __name__ == "__main__":
    save_ground_truth_dataset(DEFAULT_DATASET_PATH)
    rep = evaluate_ground_truth_dataset()
    paths = save_event_evaluation_results(rep)
    print(f"Overall: TP={rep.overall.tp} FP={rep.overall.fp} FN={rep.overall.fn} "
          f"P={_fmt_metric(rep.overall.precision)} R={_fmt_metric(rep.overall.recall)} F1={_fmt_metric(rep.overall.f1)}")
    for rm in rep.per_rule:
        print(f"  {rm.label}: TP={rm.tp} FP={rm.fp} FN={rm.fn} "
              f"P={_fmt_metric(rm.precision)} R={_fmt_metric(rm.recall)} F1={_fmt_metric(rm.f1)}")
    for s in rep.scenarios:
        if s.fp > 0 or s.fn > 0:
            print(f"  [MISMATCH] {s.eval_id}: FP={s.false_positives} FN={s.false_negatives}")
    print("Saved:", {k: str(v) for k, v in paths.items()})
