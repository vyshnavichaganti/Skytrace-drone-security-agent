"""Reproducible scale & latency benchmark suite for SKYTRACE (1k, 10k, 100k frames)."""

from __future__ import annotations

import concurrent.futures
import csv
import json
import math
import os
import platform
import sqlite3
import sys
import tempfile
import threading
import time
import tracemalloc
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import psutil
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from backend.app.agents.analyst_agent import SecurityAnalystAgent
from backend.app.agents.tools import ReadOnlyAnalystToolkit
from backend.app.alerts.engine import AlertEngine, AlertEvaluationOutcome, RulesRegistry
from backend.app.main import create_app
from backend.app.config import PROJECT_ROOT, Settings
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.event_engine.zone_manager import ZoneManager
from backend.app.memory.db import db_session, get_connection
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.text_perceiver import parse_frame_description
from backend.app.agents.summarizer import HierarchicalSummarizer
from backend.app.schemas import (
    Alert,
    AlertSeverity,
    ConfidenceAndQuality,
    DataOriginInfo,
    DetectionSummary,
    EventDNA,
    Frame,
    PatrolRun,
    RuleEvaluation,
    SecurityEvent,
    TelemetrySample,
    TelemetrySummary,
    TemporalWindow,
    TrackingSummary,
    UnifiedObservation,
    ZoneInfo,
)

RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"


class _TimedAlertEngine(AlertEngine):
    """Lightweight subclass recording cumulative rule + alert evaluation/persistence time."""

    def __init__(self, repo: EventMemoryRepository, rules: Optional[RulesRegistry] = None) -> None:
        super().__init__(repo, rules=rules)
        self.eval_time_sec: float = 0.0
        self.process_time_sec: float = 0.0
        self.eval_calls: int = 0
        self.process_calls: int = 0

    def evaluate_event_rules(
        self,
        event: SecurityEvent,
        observations: list[UnifiedObservation],
        zone: Any,
        entity_results: list[Any],
    ) -> list[tuple[RuleEvaluation, AlertSeverity, float]]:
        t0 = time.perf_counter()
        res = super().evaluate_event_rules(event, observations, zone, entity_results)
        self.eval_time_sec += time.perf_counter() - t0
        self.eval_calls += 1
        return res

    def process_alerts_for_event(
        self,
        event: SecurityEvent,
        observations: list[UnifiedObservation],
        zone: Any,
        entity_results: list[Any],
        evaluated_rules: Optional[list[tuple[RuleEvaluation, AlertSeverity, float]]] = None,
    ) -> AlertEvaluationOutcome:
        t0 = time.perf_counter()
        res = super().process_alerts_for_event(
            event, observations, zone, entity_results, evaluated_rules=evaluated_rules
        )
        self.process_time_sec += time.perf_counter() - t0
        self.process_calls += 1
        return res


class LatencyStats(BaseModel):
    samples: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float


class WorkloadBenchmarkResult(BaseModel):
    workload_frames: int
    status: str  # completed | partial_correlation_budget | partial_ingestion_budget | failed
    error: Optional[str] = None
    patrols_target: int = 0
    patrols_ingested: int = 0
    frames_ingested: int = 0
    telemetry_samples_count: int = 0
    observations_ingested: int = 0
    observations_correlated: int = 0
    events_count: int = 0
    alerts_count: int = 0
    db_file_size_mb: float = 0.0
    setup_generation_sec: float = 0.0
    ingestion_time_sec: float = 0.0
    event_correlation_time_sec: float = 0.0
    alert_evaluation_time_sec: float = 0.0
    total_processing_time_sec: float = 0.0
    ingestion_frames_per_sec: float = 0.0
    correlation_obs_per_sec: float = 0.0
    end_to_end_frames_per_sec: float = 0.0
    mean_alert_eval_per_event_ms: float = 0.0
    rss_before_mb: float = 0.0
    rss_after_mb: float = 0.0
    rss_delta_mb: float = 0.0
    tracemalloc_peak_mb: float = 0.0
    fts5_search_latency: Optional[LatencyStats] = None
    structured_query_latency: Optional[LatencyStats] = None
    event_query_latency: Optional[LatencyStats] = None
    analyst_retrieval_latency: Optional[LatencyStats] = None
    analyst_end_to_end_latency: Optional[LatencyStats] = None


class QueryScalingRow(BaseModel):
    scale_frames: int
    setup_mode: str
    observations_indexed: int
    events_indexed: int = 0
    db_file_size_mb: float
    bulk_seed_time_sec: float
    fts5_search_latency: LatencyStats
    structured_query_latency: LatencyStats
    event_query_latency: Optional[LatencyStats] = None
    analyst_retrieval_latency: LatencyStats


class WalConcurrencyResult(BaseModel):
    scale_frames: int
    journal_mode: str
    foreign_keys: int
    synchronous: int
    busy_timeout_ms: int
    duration_sec: float
    reader_threads: int
    writer_ops_completed: int
    reader_ops_completed: int
    lock_errors_count: int
    unexpected_errors: list[str] = Field(default_factory=list)
    peak_wal_size_kb: float
    checkpoint_pages_log: int
    checkpoint_pages_checkpointed: int
    checkpoint_latency_ms: float
    writer_latency: LatencyStats
    reader_latency: LatencyStats


class ApiEndpointLatencyRow(BaseModel):
    endpoint: str
    method: str
    scale_frames: int
    iterations: int
    status_200_count: int
    error_count: int
    latency: LatencyStats


class ApiConcurrencyResult(BaseModel):
    scale_frames: int
    concurrent_workers: int
    total_requests: int
    status_200_count: int
    error_count: int
    duration_sec: float
    throughput_req_per_sec: float
    latency: LatencyStats


class BenchmarkSuiteReport(BaseModel):
    generated_at: str
    random_seed: int = 42
    setup_included_in_processing_time: bool = False
    environment: dict[str, Any]
    database_settings: dict[str, Any]
    query_iterations: int
    workloads: list[WorkloadBenchmarkResult]
    query_scaling: list[QueryScalingRow]
    wal_concurrency: Optional[WalConcurrencyResult] = None
    api_endpoints: list[ApiEndpointLatencyRow] = Field(default_factory=list)
    api_concurrency: Optional[ApiConcurrencyResult] = None


def compute_latency_stats(values_ms: list[float]) -> LatencyStats:
    """Compute exact mean, median, p95, min, and max latencies in milliseconds."""
    ordered = sorted(values_ms)
    n = len(ordered)
    if n == 0:
        return LatencyStats(samples=0, mean_ms=0.0, median_ms=0.0, p95_ms=0.0, min_ms=0.0, max_ms=0.0)
    mid = n // 2
    median = ordered[mid] if n % 2 == 1 else (ordered[mid - 1] + ordered[mid]) / 2.0
    p95_idx = min(n - 1, max(0, int(math.ceil(0.95 * n)) - 1))
    return LatencyStats(
        samples=n,
        mean_ms=round(sum(ordered) / n, 3),
        median_ms=round(median, 3),
        p95_ms=round(ordered[p95_idx], 3),
        min_ms=round(ordered[0], 3),
        max_ms=round(ordered[-1], 3),
    )


def _generate_synthetic_patrol_workload(
    total_frames: int,
    *,
    frames_per_patrol: int = 500,
) -> list[dict[str, Any]]:
    """Build deterministic patrol payloads in memory (setup stage, separated from ingestion timing)."""
    templates = [
        ("zone_entrance", "Daytime sweep: silver Toyota Camry passing the main entrance."),
        ("zone_loading_bay", "Daytime: white delivery truck unloading near loading bay."),
        ("zone_perimeter_north", "Routine sweep along north perimeter fence; worker walking outside."),
        ("zone_restricted_yard", "Person wearing dark hoodie approaching restricted server yard."),
        ("zone_perimeter_north", "Nighttime patrol: dark motorcycle circling north perimeter."),
    ]
    patrols: list[dict[str, Any]] = []
    num_patrols = max(1, (total_frames + frames_per_patrol - 1) // frames_per_patrol)
    remaining = total_frames
    base_wall = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)

    for p_idx in range(num_patrols):
        count = min(frames_per_patrol, remaining)
        remaining -= count
        run_id = f"bench_r{p_idx:04d}"
        run = PatrolRun(
            run_id=run_id,
            video_path=f"benchmark://synthetic_{total_frames}_{p_idx}",
            video_origin="synthetic_scenario",
            telemetry_origin="simulated_telemetry",
            fps_source=1.0,
            fps_analyzed=1.0,
            status="running",
        )
        telemetry: list[TelemetrySample] = []
        frames: list[Frame] = []
        observations: list[UnifiedObservation] = []

        for f_idx in range(count):
            ts = float(f_idx * 2)
            if f_idx % 100 == 50:
                zone_id, desc = templates[3]
            elif f_idx % 100 == 75:
                zone_id, desc = templates[4]
            else:
                zone_id, desc = templates[f_idx % 3]

            frame_id = f"{run_id}_f{f_idx:05d}"
            telemetry.append(
                TelemetrySample(
                    run_id=run_id,
                    timestamp_sec=ts,
                    lat=12.9700 + 0.00001 * f_idx,
                    lon=77.5900 + 0.00001 * f_idx,
                    alt_m=30.0,
                    heading_deg=90.0,
                    speed_mps=2.0,
                    camera_zone_hint=zone_id,
                    data_origin="simulated_telemetry",
                )
            )
            frames.append(
                Frame(
                    frame_id=frame_id,
                    run_id=run_id,
                    frame_index=f_idx,
                    timestamp_sec=ts,
                    wall_ts_utc=base_wall,
                    telemetry_quality="matched",
                )
            )
            observations.extend(
                parse_frame_description(
                    desc,
                    frame_id=frame_id,
                    run_id=run_id,
                    timestamp_sec=ts,
                    zone_hint=zone_id,
                )
            )

        patrols.append(
            {
                "run": run,
                "telemetry": telemetry,
                "frames": frames,
                "observations": observations,
            }
        )
    return patrols


def _measure_query_latencies(
    repo: EventMemoryRepository,
    sample_run_id: str,
    query_iterations: int,
    *,
    run_analyst_e2e: bool = True,
) -> tuple[LatencyStats, LatencyStats, LatencyStats, LatencyStats, Optional[LatencyStats]]:
    fts_terms = ["hoodie", "motorcycle", "entrance", "camry", "delivery"]
    fts_lat: list[float] = []
    struct_lat: list[float] = []
    event_lat: list[float] = []
    retrieval_lat: list[float] = []
    analyst_lat: list[float] = []

    toolkit = ReadOnlyAnalystToolkit(repo)

    for i in range(query_iterations):
        term = fts_terms[i % len(fts_terms)]

        t0 = time.perf_counter()
        repo.search_observations_fts(term, limit=50)
        fts_lat.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        repo.list_observations(run_id=sample_run_id, object_label="person", limit=100)
        struct_lat.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        repo.list_events(run_id=sample_run_id, limit=50)
        repo.search_events_fts("restricted", limit=30)
        event_lat.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        toolkit.search_frames(query=term, run_id=sample_run_id, limit=30)
        toolkit.query_events(run_id=sample_run_id, limit=30)
        retrieval_lat.append((time.perf_counter() - t0) * 1000.0)

    e2e_stats: Optional[LatencyStats] = None
    if run_analyst_e2e:
        analyst = SecurityAnalystAgent(repo)
        analyst_questions = [
            "What happened near the entrance?",
            "Show alerts in the restricted server yard.",
            "Summarize this patrol.",
        ]
        for i in range(min(10, query_iterations)):
            q = analyst_questions[i % len(analyst_questions)]
            t0 = time.perf_counter()
            analyst.ask(q, run_id=sample_run_id)
            analyst_lat.append((time.perf_counter() - t0) * 1000.0)
        e2e_stats = compute_latency_stats(analyst_lat)

    return (
        compute_latency_stats(fts_lat),
        compute_latency_stats(struct_lat),
        compute_latency_stats(event_lat),
        compute_latency_stats(retrieval_lat),
        e2e_stats,
    )


def run_single_workload(
    total_frames: int,
    *,
    query_iterations: int = 25,
    ingestion_budget_sec: float = 240.0,
    correlation_budget_sec: float = 260.0,
) -> WorkloadBenchmarkResult:
    """Execute one isolated full-pipeline benchmark workload against a temporary SQLite DB."""
    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    tracemalloc.start()

    try:
        t_setup0 = time.perf_counter()
        patrol_batches = _generate_synthetic_patrol_workload(total_frames, frames_per_patrol=500)
        setup_sec = time.perf_counter() - t_setup0

        zone_manager = ZoneManager.from_yaml(PROJECT_ROOT / "backend" / "config" / "zones.yaml")
        rules = RulesRegistry.from_yaml(PROJECT_ROOT / "backend" / "config" / "rules.yaml")

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / f"bench_{total_frames}.db"
            repo = EventMemoryRepository(db_path)

            frames_by_id: dict[str, Frame] = {}
            telemetry_by_run: dict[str, list[TelemetrySample]] = {}
            ingested_batches: list[dict[str, Any]] = []
            tel_count = 0
            frames_ingested = 0
            obs_ingested = 0
            ingest_timed_out = False

            # Stage 1: Exact repository ingestion time (using existing unmodified methods)
            t_ingest0 = time.perf_counter()
            for batch in patrol_batches:
                if (time.perf_counter() - t_ingest0) >= ingestion_budget_sec:
                    ingest_timed_out = True
                    break

                rid = batch["run"].run_id
                repo.create_patrol_run(batch["run"])
                saved_tel = repo.add_telemetry_samples(batch["telemetry"])
                tel_count += len(saved_tel)
                telemetry_by_run[rid] = saved_tel

                persisted_frames: list[Frame] = []
                batch_obs: list[UnifiedObservation] = []
                obs_by_fid: dict[str, list[UnifiedObservation]] = {}
                for ob in batch["observations"]:
                    obs_by_fid.setdefault(ob.frame_id, []).append(ob)

                for idx, fr in enumerate(batch["frames"]):
                    if idx % 25 == 0 and (time.perf_counter() - t_ingest0) >= ingestion_budget_sec:
                        ingest_timed_out = True
                        break
                    paired = fr.model_copy(update={"telemetry_sample_id": saved_tel[idx].sample_id})
                    repo.create_frame(paired)
                    frames_by_id[paired.frame_id] = paired
                    persisted_frames.append(paired)
                    frames_ingested += 1
                    batch_obs.extend(obs_by_fid.get(paired.frame_id, []))

                if batch_obs:
                    repo.add_observations(batch_obs)
                    obs_ingested += len(batch_obs)

                ingested_batches.append(
                    {"run": batch["run"], "frames": persisted_frames, "observations": batch_obs}
                )
                if ingest_timed_out:
                    break

            ingest_sec = time.perf_counter() - t_ingest0
            print(
                f"    [{total_frames:,}] stage=ingest done frames={frames_ingested:,} "
                f"obs={obs_ingested:,} in {ingest_sec:.2f}s (timed_out={ingest_timed_out})",
                flush=True,
            )

            # Stage 2 & 3: Correlation + Alert Evaluation (using unmodified TemporalEventCorrelator)
            timed_alert = _TimedAlertEngine(repo, rules=rules)
            correlator = TemporalEventCorrelator(
                repo,
                zone_manager=zone_manager,
                alert_engine=timed_alert,
            )

            obs_correlated = 0
            corr_timed_out = False
            t_corr0 = time.perf_counter()
            for batch in ingested_batches:
                rid = batch["run"].run_id
                ordered_obs = sorted(
                    batch["observations"],
                    key=lambda o: (o.timestamp_sec, o.observation_id),
                )
                for idx, obs in enumerate(ordered_obs):
                    if idx % 10 == 0 and (time.perf_counter() - t_corr0) >= correlation_budget_sec:
                        corr_timed_out = True
                        break
                    correlator.process_observation(
                        obs,
                        telemetry_samples=telemetry_by_run[rid],
                        frames_by_id=frames_by_id,
                    )
                    obs_correlated += 1
                if corr_timed_out:
                    break
                repo.update_patrol_run(rid, "completed")
            corr_total_sec = time.perf_counter() - t_corr0
            alert_sec = timed_alert.eval_time_sec + timed_alert.process_time_sec
            pure_corr_sec = max(0.0, corr_total_sec - alert_sec)

            # Stage 4: Query & Analyst latencies on the resulting database
            sample_run_id = ingested_batches[0]["run"].run_id if ingested_batches else "bench_r0000"
            fts_stats, struct_stats, event_stats, ret_stats, e2e_stats = _measure_query_latencies(
                repo,
                sample_run_id,
                query_iterations,
                run_analyst_e2e=(obs_correlated > 0),
            )

            counts = repo.get_dashboard_counts()
            db_size_mb = db_path.stat().st_size / (1024.0 * 1024.0) if db_path.exists() else 0.0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rss_after_mb = proc.memory_info().rss / (1024.0 * 1024.0)
            total_proc_sec = ingest_sec + corr_total_sec
            mean_alert_ms = (
                (alert_sec * 1000.0) / max(1, timed_alert.process_calls)
                if timed_alert.process_calls > 0
                else 0.0
            )
            e2e_fps = (
                frames_ingested / total_proc_sec
                if total_proc_sec > 0 and obs_correlated == obs_ingested and not ingest_timed_out
                else (obs_correlated / total_proc_sec if total_proc_sec > 0 else 0.0)
            )

            if ingest_timed_out:
                status = "partial_ingestion_budget"
                error = (
                    f"Single-frame SQLite WAL ingestion reached {ingestion_budget_sec:.0f}s budget at "
                    f"{frames_ingested:,}/{total_frames:,} frames."
                )
            elif corr_timed_out:
                status = "partial_correlation_budget"
                error = (
                    f"Per-observation correlation reached {correlation_budget_sec:.0f}s budget at "
                    f"{obs_correlated:,}/{obs_ingested:,} observations."
                )
            else:
                status = "completed"
                error = None

            return WorkloadBenchmarkResult(
                workload_frames=total_frames,
                status=status,
                error=error,
                patrols_target=len(patrol_batches),
                patrols_ingested=len(ingested_batches),
                frames_ingested=frames_ingested,
                telemetry_samples_count=tel_count,
                observations_ingested=obs_ingested,
                observations_correlated=obs_correlated,
                events_count=counts["total_events"],
                alerts_count=counts["total_alerts"],
                db_file_size_mb=round(db_size_mb, 3),
                setup_generation_sec=round(setup_sec, 4),
                ingestion_time_sec=round(ingest_sec, 4),
                event_correlation_time_sec=round(pure_corr_sec, 4),
                alert_evaluation_time_sec=round(alert_sec, 4),
                total_processing_time_sec=round(total_proc_sec, 4),
                ingestion_frames_per_sec=round(frames_ingested / ingest_sec, 2) if ingest_sec > 0 else 0.0,
                correlation_obs_per_sec=round(obs_correlated / corr_total_sec, 2) if corr_total_sec > 0 else 0.0,
                end_to_end_frames_per_sec=round(e2e_fps, 2),
                mean_alert_eval_per_event_ms=round(mean_alert_ms, 3),
                rss_before_mb=round(rss_before_mb, 2),
                rss_after_mb=round(rss_after_mb, 2),
                rss_delta_mb=round(rss_after_mb - rss_before_mb, 2),
                tracemalloc_peak_mb=round(peak_bytes / (1024.0 * 1024.0), 2),
                fts5_search_latency=fts_stats,
                structured_query_latency=struct_stats,
                event_query_latency=event_stats,
                analyst_retrieval_latency=ret_stats,
                analyst_end_to_end_latency=e2e_stats,
            )
    except Exception as exc:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        return WorkloadBenchmarkResult(
            workload_frames=total_frames,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        )


def _build_bulk_seed_events_and_alerts(
    patrol_batches: list[dict[str, Any]],
) -> tuple[list[tuple[Any, ...]], list[tuple[str, str]], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Generate deterministic SecurityEvent, event_frames, events_fts, and Alert rows."""
    event_rows: list[tuple[Any, ...]] = []
    event_frame_rows: list[tuple[str, str]] = []
    event_fts_rows: list[tuple[Any, ...]] = []
    alert_rows: list[tuple[Any, ...]] = []

    now_iso = datetime.now(timezone.utc).isoformat()
    base_dna = EventDNA(
        event_id="evt_tpl",
        run_id="run_tpl",
        event_type="restricted_zone_activity",
        data_origin=DataOriginInfo(video_source="synthetic_scenario", telemetry_source="simulated_telemetry"),
        temporal=TemporalWindow(start_ts_sec=0.0, end_ts_sec=10.0, duration_sec=10.0),
        detections=DetectionSummary(primary_class="person", observation_count=1),
        tracking=TrackingSummary(identity_scope="intra_clip_tracker"),
        telemetry=TelemetrySummary(telemetry_quality="matched", mean_altitude_m=30.0),
        zone=ZoneInfo(zone_id="zone_restricted_yard", zone_label="Restricted Server Yard", restriction_level="restricted"),
        rule_evaluation=RuleEvaluation(
            triggered=True,
            rule_id="RULE_RESTRICTED_ZONE",
            rule_version="1.0",
            reason="Benchmark restricted yard entry.",
        ),
        confidence_and_quality=ConfidenceAndQuality(overall_confidence=0.82, evidence_quality="medium"),
    )

    ev_global_idx = 0
    for batch in patrol_batches:
        run_id = batch["run"].run_id
        frames: list[Frame] = batch["frames"]
        obs_by_fid: dict[str, UnifiedObservation] = {o.frame_id: o for o in batch["observations"]}

        for start_i in range(0, len(frames), 10):
            chunk = frames[start_i : start_i + 10]
            if not chunk:
                continue
            ev_global_idx += 1
            evt_id = f"evt_{run_id}_{ev_global_idx:06d}"
            first_f = chunk[0]
            last_f = chunk[-1]
            obs_first = obs_by_fid.get(first_f.frame_id)
            zone_id = obs_first.zone_id if obs_first and obs_first.zone_id else "zone_restricted_yard"
            pclass = obs_first.object_label if obs_first else "person"
            is_restricted = zone_id == "zone_restricted_yard" or (ev_global_idx % 5 == 0)
            rule_id = "RULE_RESTRICTED_ZONE" if is_restricted else "NONE"
            summary_text = (
                f"{pclass} observed in {zone_id} from t={first_f.timestamp_sec:.1f}s to t={last_f.timestamp_sec:.1f}s."
            )
            fids = [f.frame_id for f in chunk]
            oids = [obs_by_fid[fid].observation_id for fid in fids if fid in obs_by_fid]
            dna_obj = base_dna.model_copy(
                update={
                    "event_id": evt_id,
                    "run_id": run_id,
                    "event_type": "restricted_zone_activity" if is_restricted else "patrol_observation",
                    "temporal": TemporalWindow(
                        start_ts_sec=first_f.timestamp_sec,
                        end_ts_sec=last_f.timestamp_sec,
                        duration_sec=max(0.0, last_f.timestamp_sec - first_f.timestamp_sec),
                    ),
                    "source_frame_ids": fids,
                    "related_observation_ids": oids,
                    "detections": DetectionSummary(primary_class=pclass, observation_count=len(oids) or 1),
                    "zone": ZoneInfo(
                        zone_id=zone_id,
                        zone_label=zone_id.replace("_", " "),
                        restriction_level="restricted" if zone_id == "zone_restricted_yard" else "monitored",
                    ),
                    "rule_evaluation": RuleEvaluation(
                        triggered=is_restricted,
                        rule_id=rule_id,
                        rule_version="1.0",
                        reason="Benchmark rule trace.",
                    ),
                }
            )
            event_rows.append(
                (
                    evt_id,
                    run_id,
                    None,
                    pclass,
                    zone_id,
                    first_f.timestamp_sec,
                    last_f.timestamp_sec,
                    max(0.0, last_f.timestamp_sec - first_f.timestamp_sec),
                    0.82,
                    "medium",
                    "[]",
                    "unreviewed",
                    summary_text,
                    dna_obj.model_dump_json(),
                    now_iso,
                )
            )
            for fid in fids:
                event_frame_rows.append((evt_id, fid))
            event_fts_rows.append(
                (
                    evt_id,
                    run_id,
                    zone_id,
                    pclass,
                    rule_id,
                    summary_text,
                    obs_first.description if obs_first else "",
                    "",
                )
            )
            if is_restricted and (ev_global_idx % 5 == 0):
                alt_id = f"alt_{run_id}_{ev_global_idx:06d}"
                trace = {
                    "rule_id": rule_id,
                    "zone_id": zone_id,
                    "primary_class": pclass,
                    "frame_ids": fids[:3],
                    "reason": "Benchmark restricted activity alert.",
                }
                alert_rows.append(
                    (
                        alt_id,
                        evt_id,
                        run_id,
                        rule_id,
                        "high",
                        "active",
                        0,
                        last_f.timestamp_sec + 120.0,
                        json.dumps(trace),
                        now_iso,
                    )
                )

    return event_rows, event_frame_rows, event_fts_rows, alert_rows


def _bulk_seed_benchmark_db(
    db_path: Path,
    scale_frames: int,
    *,
    frames_per_patrol: int = 1000,
) -> tuple[EventMemoryRepository, list[dict[str, Any]], float, int, int]:
    """Bulk-seed a temporary SQLite WAL DB cleanly inside one transaction for query/API scaling tests."""
    patrol_batches = _generate_synthetic_patrol_workload(scale_frames, frames_per_patrol=frames_per_patrol)
    repo = EventMemoryRepository(db_path)

    event_rows, event_frame_rows, event_fts_rows, alert_rows = _build_bulk_seed_events_and_alerts(patrol_batches)

    t_seed0 = time.perf_counter()
    sample_id_seq = 0
    with db_session(db_path) as conn:
        for batch in patrol_batches:
            r = batch["run"]
            conn.execute(
                """
                INSERT INTO patrol_runs (
                    run_id, video_path, video_origin, telemetry_origin,
                    fps_source, fps_analyzed, started_at, completed_at, status, pipeline_metrics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r.run_id,
                    r.video_path,
                    r.video_origin,
                    r.telemetry_origin,
                    r.fps_source,
                    r.fps_analyzed,
                    r.started_at.isoformat(),
                    r.started_at.isoformat(),
                    "completed",
                    "{}",
                ),
            )
            tel_params: list[tuple[Any, ...]] = []
            frame_params: list[tuple[Any, ...]] = []
            for fr, tel in zip(batch["frames"], batch["telemetry"]):
                sample_id_seq += 1
                tel_params.append(
                    (
                        sample_id_seq,
                        tel.run_id,
                        tel.timestamp_sec,
                        tel.lat,
                        tel.lon,
                        tel.alt_m,
                        tel.heading_deg,
                        tel.speed_mps,
                        92.0,
                        tel.camera_zone_hint,
                        tel.data_origin,
                    )
                )
                frame_params.append(
                    (
                        fr.frame_id,
                        fr.run_id,
                        fr.frame_index,
                        fr.timestamp_sec,
                        fr.wall_ts_utc.isoformat() if fr.wall_ts_utc else None,
                        sample_id_seq,
                        fr.telemetry_quality,
                    )
                )
            conn.executemany(
                """
                INSERT INTO telemetry_samples (
                    sample_id, run_id, timestamp_sec, lat, lon, alt_m,
                    heading_deg, speed_mps, battery_pct, camera_zone_hint, data_origin
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tel_params,
            )
            conn.executemany(
                """
                INSERT INTO frames (
                    frame_id, run_id, frame_index, timestamp_sec, wall_ts_utc,
                    telemetry_sample_id, telemetry_quality
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                frame_params,
            )
            conn.executemany(
                """
                INSERT INTO observations (
                    observation_id, run_id, frame_id, timestamp_sec, source_type,
                    object_label, attributes_json, color, vehicle_make_model,
                    bbox_json, confidence, confidence_tier, tracker_id, detection_id,
                    description, zone_id, uncertainty_json, descriptor_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        o.observation_id,
                        o.run_id,
                        o.frame_id,
                        o.timestamp_sec,
                        o.source_type,
                        o.object_label,
                        json.dumps(o.attributes),
                        o.color,
                        o.vehicle_make_model,
                        None,
                        None,
                        None,
                        None,
                        None,
                        o.description,
                        o.zone_id,
                        json.dumps(o.uncertainty_notes),
                        None,
                        o.created_at.isoformat(),
                    )
                    for o in batch["observations"]
                ],
            )
            conn.executemany(
                """
                INSERT INTO observations_fts (
                    observation_id, run_id, frame_id, source_type, object_label,
                    color, vehicle_make_model, zone_id, description, attributes_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        o.observation_id,
                        o.run_id,
                        o.frame_id,
                        o.source_type,
                        o.object_label,
                        o.color or "",
                        o.vehicle_make_model or "",
                        o.zone_id or "",
                        o.description,
                        " ".join(f"{k} {v}" for k, v in o.attributes.items() if v),
                    )
                    for o in batch["observations"]
                ],
            )

        conn.executemany(
            """
            INSERT INTO events (
                event_id, run_id, tracker_id, primary_class, zone_id,
                start_ts_sec, end_ts_sec, duration_sec, confidence,
                evidence_quality, degradation_flags_json, review_status,
                summary_text, dna_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            event_rows,
        )
        conn.executemany(
            "INSERT INTO event_frames (event_id, frame_id) VALUES (?, ?)",
            event_frame_rows,
        )
        conn.executemany(
            """
            INSERT INTO events_fts (
                event_id, run_id, zone_id, primary_class, rule_id,
                summary_text, vlm_text, review_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            event_fts_rows,
        )
        if alert_rows:
            conn.executemany(
                """
                INSERT INTO alerts (
                    alert_id, event_id, run_id, rule_id, severity,
                    status, suppressed_count, cooldown_until_ts, rule_trace_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                alert_rows,
            )

    seed_sec = time.perf_counter() - t_seed0
    obs_total = sum(len(b["observations"]) for b in patrol_batches)
    return repo, patrol_batches, seed_sec, obs_total, len(event_rows)


def run_query_scaling_benchmark(
    scales: tuple[int, ...] = (1000, 10000, 100000),
    *,
    query_iterations: int = 30,
) -> list[QueryScalingRow]:
    """Measure true FTS5/SQLite/event/toolkit query latency at 1k, 10k, and 100k indexed rows."""
    rows: list[QueryScalingRow] = []
    for scale in scales:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / f"query_scale_{scale}.db"
            repo, patrol_batches, seed_sec, obs_total, events_total = _bulk_seed_benchmark_db(
                db_path, scale, frames_per_patrol=1000
            )
            sample_run_id = patrol_batches[0]["run"].run_id
            fts_stats, struct_stats, event_stats, ret_stats, _ = _measure_query_latencies(
                repo,
                sample_run_id,
                query_iterations,
                run_analyst_e2e=False,
            )
            db_size_mb = db_path.stat().st_size / (1024.0 * 1024.0) if db_path.exists() else 0.0
            rows.append(
                QueryScalingRow(
                    scale_frames=scale,
                    setup_mode="bulk_transaction_seeded_query_benchmark",
                    observations_indexed=obs_total,
                    events_indexed=events_total,
                    db_file_size_mb=round(db_size_mb, 3),
                    bulk_seed_time_sec=round(seed_sec, 4),
                    fts5_search_latency=fts_stats,
                    structured_query_latency=struct_stats,
                    event_query_latency=event_stats,
                    analyst_retrieval_latency=ret_stats,
                )
            )
    return rows


def run_sqlite_wal_concurrency_benchmark(
    *,
    scale_frames: int = 1000,
    duration_sec: float = 3.0,
    reader_threads: int = 4,
) -> WalConcurrencyResult:
    """Verify SQLite WAL concurrent read/write safety, busy_timeout behavior, and checkpointing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "wal_concurrency.db"
        repo, patrol_batches, _, _, _ = _bulk_seed_benchmark_db(db_path, scale_frames, frames_per_patrol=500)
        sample_run_id = patrol_batches[0]["run"].run_id

        conn = get_connection(db_path)
        try:
            jm = str(conn.execute("PRAGMA journal_mode;").fetchone()[0])
            fk = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
            sync = int(conn.execute("PRAGMA synchronous;").fetchone()[0])
            busy = int(conn.execute("PRAGMA busy_timeout;").fetchone()[0])
        finally:
            conn.close()

        wal_file = Path(f"{db_path}-wal")
        stop_flag = threading.Event()
        writer_lat: list[float] = []
        reader_lat: list[float] = []
        lock_errors = 0
        unexpected: list[str] = []
        peak_wal_bytes = 0
        metrics_lock = threading.Lock()

        def writer_worker() -> None:
            nonlocal lock_errors, peak_wal_bytes
            w_idx = 0
            # Keep one shared read snapshot open intermittently or sample WAL safely
            while not stop_flag.is_set():
                w_idx += 1
                fid = f"wal_w_{w_idx:05d}"
                ts = float(scale_frames * 2 + w_idx)
                frame = Frame(
                    frame_id=fid,
                    run_id=sample_run_id,
                    frame_index=scale_frames + w_idx,
                    timestamp_sec=ts,
                    telemetry_quality="matched",
                )
                obs = UnifiedObservation(
                    observation_id=f"obs_wal_{w_idx:05d}",
                    run_id=sample_run_id,
                    frame_id=fid,
                    timestamp_sec=ts,
                    source_type="text",
                    object_label="truck",
                    zone_id="zone_entrance",
                    description="Concurrent writer synthetic truck observation.",
                )
                t0 = time.perf_counter()
                try:
                    repo.create_frame(frame)
                    repo.add_observations([obs])
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    try:
                        wal_sz = wal_file.stat().st_size if wal_file.exists() else 0
                    except OSError:
                        wal_sz = 0
                    with metrics_lock:
                        writer_lat.append(elapsed_ms)
                        if wal_sz > peak_wal_bytes:
                            peak_wal_bytes = wal_sz
                except Exception as exc:
                    with metrics_lock:
                        if "locked" in str(exc).lower():
                            lock_errors += 1
                        else:
                            unexpected.append(f"writer:{type(exc).__name__}:{exc}")

        def reader_worker(worker_id: int) -> None:
            nonlocal lock_errors
            r_idx = 0
            terms = ("hoodie", "truck", "entrance", "motorcycle")
            while not stop_flag.is_set():
                r_idx += 1
                term = terms[(worker_id + r_idx) % len(terms)]
                t0 = time.perf_counter()
                try:
                    if r_idx % 3 == 0:
                        repo.search_observations_fts(term, limit=25)
                    elif r_idx % 3 == 1:
                        repo.list_events(run_id=sample_run_id, limit=25)
                    else:
                        repo.list_alerts(run_id=sample_run_id, limit=25)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    with metrics_lock:
                        reader_lat.append(elapsed_ms)
                except Exception as exc:
                    with metrics_lock:
                        if "locked" in str(exc).lower():
                            lock_errors += 1
                        else:
                            unexpected.append(f"reader{worker_id}:{type(exc).__name__}:{exc}")

        t_start = time.perf_counter()
        threads = [threading.Thread(target=writer_worker, daemon=True)]
        for rid_idx in range(reader_threads):
            threads.append(threading.Thread(target=reader_worker, args=(rid_idx,), daemon=True))
        for t in threads:
            t.start()
        time.sleep(duration_sec)
        stop_flag.set()
        for t in threads:
            t.join(timeout=5.0)
        actual_duration = time.perf_counter() - t_start

        # Verify WAL checkpoint completes cleanly after concurrent traffic
        ckpt_conn = get_connection(db_path)
        try:
            t_ckpt0 = time.perf_counter()
            row = ckpt_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
            ckpt_ms = (time.perf_counter() - t_ckpt0) * 1000.0
            pages_log = int(row[1]) if row and len(row) >= 3 else 0
            pages_ckpt = int(row[2]) if row and len(row) >= 3 else 0
        finally:
            ckpt_conn.close()

        return WalConcurrencyResult(
            scale_frames=scale_frames,
            journal_mode=jm,
            foreign_keys=fk,
            synchronous=sync,
            busy_timeout_ms=busy,
            duration_sec=round(actual_duration, 3),
            reader_threads=reader_threads,
            writer_ops_completed=len(writer_lat),
            reader_ops_completed=len(reader_lat),
            lock_errors_count=lock_errors,
            unexpected_errors=unexpected[:10],
            peak_wal_size_kb=round(peak_wal_bytes / 1024.0, 2),
            checkpoint_pages_log=pages_log,
            checkpoint_pages_checkpointed=pages_ckpt,
            checkpoint_latency_ms=round(ckpt_ms, 3),
            writer_latency=compute_latency_stats(writer_lat),
            reader_latency=compute_latency_stats(reader_lat),
        )


def run_api_responsiveness_benchmark(
    *,
    scale_frames: int = 10000,
    iterations: int = 15,
    concurrent_workers: int = 4,
) -> tuple[list[ApiEndpointLatencyRow], ApiConcurrencyResult]:
    """Measure FastAPI endpoint responsiveness & concurrent HTTP reads against a populated SQLite DB."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / f"api_load_{scale_frames}.db"
        _, patrol_batches, _, _, _ = _bulk_seed_benchmark_db(db_path, scale_frames, frames_per_patrol=500)
        sample_run_id = patrol_batches[0]["run"].run_id

        app = create_app(
            Settings(
                _env_file=None,
                SKYTRACE_DB_PATH=str(db_path),
                GEMINI_API_KEY="",
            )
        )
        endpoints: list[tuple[str, str, Optional[dict[str, Any]]]] = [
            ("GET", "/health", None),
            ("GET", "/api/dashboard/summary", None),
            ("GET", "/api/patrols?limit=50", None),
            ("GET", f"/api/patrols/{sample_run_id}", None),
            ("GET", f"/api/patrols/{sample_run_id}/frames", None),
            ("GET", f"/api/patrols/{sample_run_id}/observations?q=hoodie&limit=50", None),
            ("GET", f"/api/patrols/{sample_run_id}/events?limit=100", None),
            ("GET", f"/api/patrols/{sample_run_id}/alerts?limit=100", None),
            (
                "POST",
                "/api/analyst/ask",
                {"question": "What happened near the main entrance?", "run_id": sample_run_id},
            ),
        ]

        rows: list[ApiEndpointLatencyRow] = []
        with TestClient(app) as client:
            for method, url, body in endpoints:
                lats: list[float] = []
                ok_count = 0
                err_count = 0
                ep_iters = min(10, iterations) if method == "POST" else iterations
                for _ in range(ep_iters):
                    t0 = time.perf_counter()
                    if method == "GET":
                        resp = client.get(url)
                    else:
                        resp = client.post(url, json=body)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    if resp.status_code == 200:
                        ok_count += 1
                    else:
                        err_count += 1
                rows.append(
                    ApiEndpointLatencyRow(
                        endpoint=url.replace(sample_run_id, "{run_id}"),
                        method=method,
                        scale_frames=scale_frames,
                        iterations=ep_iters,
                        status_200_count=ok_count,
                        error_count=err_count,
                        latency=compute_latency_stats(lats),
                    )
                )

            # Concurrent read/query mix through TestClient
            mix_urls = [
                "/api/dashboard/summary",
                "/api/patrols?limit=50",
                f"/api/patrols/{sample_run_id}/observations?q=hoodie&limit=50",
                f"/api/patrols/{sample_run_id}/events?limit=50",
                f"/api/patrols/{sample_run_id}/alerts?limit=50",
            ]
            total_conc = max(8, concurrent_workers * iterations)
            conc_lats: list[float] = []
            conc_ok = 0
            conc_err = 0
            conc_lock = threading.Lock()

            def _hit(idx: int) -> None:
                nonlocal conc_ok, conc_err
                u = mix_urls[idx % len(mix_urls)]
                t0 = time.perf_counter()
                resp = client.get(u)
                dt = (time.perf_counter() - t0) * 1000.0
                with conc_lock:
                    conc_lats.append(dt)
                    if resp.status_code == 200:
                        conc_ok += 1
                    else:
                        conc_err += 1

            t_c0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_workers) as pool:
                list(pool.map(_hit, range(total_conc)))
            conc_dur = time.perf_counter() - t_c0

            conc_res = ApiConcurrencyResult(
                scale_frames=scale_frames,
                concurrent_workers=concurrent_workers,
                total_requests=total_conc,
                status_200_count=conc_ok,
                error_count=conc_err,
                duration_sec=round(conc_dur, 4),
                throughput_req_per_sec=round(total_conc / max(1e-6, conc_dur), 2),
                latency=compute_latency_stats(conc_lats),
            )
            return rows, conc_res


def collect_runtime_environment() -> tuple[dict[str, Any], dict[str, Any]]:
    """Capture actual hardware, Python, and SQLite configuration metadata."""
    vm = psutil.virtual_memory()
    env_info = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024.0 ** 3), 2),
        "python_version": sys.version.split()[0],
        "sqlite_version": sqlite3.sqlite_version,
    }
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_p = Path(tmp_dir) / "pragma_probe.db"
        EventMemoryRepository(db_p)
        conn = get_connection(db_p)
        try:
            jm = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
            sync = conn.execute("PRAGMA synchronous;").fetchone()[0]
            busy = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        finally:
            conn.close()
    db_settings = {
        "storage": "Temporary local SQLite database per workload",
        "journal_mode": str(jm),
        "foreign_keys": int(fk),
        "synchronous": int(sync),
        "busy_timeout_ms": int(busy),
        "fts5_tokenizer": "porter unicode61",
    }
    return env_info, db_settings


def run_benchmark_suite(
    workloads: tuple[int, ...] = (1000, 10000, 100000),
    *,
    query_iterations: int = 25,
) -> BenchmarkSuiteReport:
    """Run 1K/10K/100K pipeline workloads, query scaling, WAL concurrency, and API load benchmarks."""
    env_info, db_settings = collect_runtime_environment()
    results: list[WorkloadBenchmarkResult] = []
    budgets = {
        1000: (120.0, 240.0),
        10000: (300.0, 650.0),
        100000: (90.0, 90.0),
    }

    for size in workloads:
        ing_b, corr_b = budgets.get(size, (120.0, 120.0))
        print(
            f"[Benchmark] Running pipeline workload: {size:,} frames "
            f"(budgets: ingest={ing_b}s, corr={corr_b}s)...",
            flush=True,
        )
        res = run_single_workload(
            size,
            query_iterations=query_iterations,
            ingestion_budget_sec=ing_b,
            correlation_budget_sec=corr_b,
        )
        results.append(res)
        print(
            f"  -> status={res.status} ingested={res.frames_ingested:,} ({res.ingestion_time_sec}s, {res.ingestion_frames_per_sec} f/s) "
            f"correlated={res.observations_correlated:,} corr={res.event_correlation_time_sec}s "
            f"alert={res.alert_evaluation_time_sec}s e2e_fps={res.end_to_end_frames_per_sec} rss_delta={res.rss_delta_mb}MB",
            flush=True,
        )

    print("[Benchmark] Running FTS5 & SQLite query scaling benchmark (1k, 10k, 100k rows)...", flush=True)
    scaling = run_query_scaling_benchmark(workloads, query_iterations=30)
    for row in scaling:
        print(
            f"  -> scale={row.scale_frames:,} seed={row.bulk_seed_time_sec}s "
            f"size={row.db_file_size_mb}MB "
            f"fts5_p95={row.fts5_search_latency.p95_ms}ms "
            f"struct_p95={row.structured_query_latency.p95_ms}ms "
            f"event_p95={row.event_query_latency.p95_ms if row.event_query_latency else 'n/a'}ms "
            f"toolkit_p95={row.analyst_retrieval_latency.p95_ms}ms",
            flush=True,
        )

    print("[Benchmark] Running SQLite WAL concurrent read/write & checkpoint test...", flush=True)
    wal_res = run_sqlite_wal_concurrency_benchmark(scale_frames=1000, duration_sec=3.0, reader_threads=4)
    print(
        f"  -> WAL writes={wal_res.writer_ops_completed} reads={wal_res.reader_ops_completed} "
        f"lock_errors={wal_res.lock_errors_count} reader_p95={wal_res.reader_latency.p95_ms}ms "
        f"writer_p95={wal_res.writer_latency.p95_ms}ms",
        flush=True,
    )

    print("[Benchmark] Running FastAPI responsiveness benchmark at 10,000 indexed frames...", flush=True)
    api_rows, api_conc = run_api_responsiveness_benchmark(scale_frames=10000, iterations=15, concurrent_workers=4)
    print(
        f"  -> API concurrent reads={api_conc.total_requests} 200_ok={api_conc.status_200_count} "
        f"throughput={api_conc.throughput_req_per_sec} req/s p95={api_conc.latency.p95_ms}ms",
        flush=True,
    )

    return BenchmarkSuiteReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        random_seed=42,
        setup_included_in_processing_time=False,
        environment=env_info,
        database_settings=db_settings,
        query_iterations=query_iterations,
        workloads=results,
        query_scaling=scaling,
        wal_concurrency=wal_res,
        api_endpoints=api_rows,
        api_concurrency=api_conc,
    )


def save_benchmark_results(
    report: BenchmarkSuiteReport,
    output_dir: Path = RESULTS_DIR,
) -> dict[str, Path]:
    """Persist benchmark report artifacts in JSON and CSV formats."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_summary.json"
    csv_path = output_dir / "benchmark_results.csv"
    qscale_csv = output_dir / "query_scaling_results.csv"
    wal_csv = output_dir / "wal_concurrency_results.csv"
    api_csv = output_dir / "api_latency_under_load.csv"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "workload_frames",
                "status",
                "frames_ingested",
                "observations_ingested",
                "observations_correlated",
                "events_count",
                "alerts_count",
                "db_file_size_mb",
                "setup_generation_sec",
                "ingestion_time_sec",
                "event_correlation_time_sec",
                "alert_evaluation_time_sec",
                "mean_alert_eval_per_event_ms",
                "total_processing_time_sec",
                "ingestion_frames_per_sec",
                "correlation_obs_per_sec",
                "end_to_end_frames_per_sec",
                "rss_delta_mb",
                "tracemalloc_peak_mb",
                "fts5_median_ms",
                "fts5_p95_ms",
                "structured_median_ms",
                "structured_p95_ms",
                "event_query_median_ms",
                "event_query_p95_ms",
                "analyst_retrieval_median_ms",
                "analyst_retrieval_p95_ms",
                "analyst_e2e_median_ms",
                "analyst_e2e_p95_ms",
                "error",
            ],
        )
        writer.writeheader()
        for w in report.workloads:
            writer.writerow(
                {
                    "workload_frames": w.workload_frames,
                    "status": w.status,
                    "frames_ingested": w.frames_ingested,
                    "observations_ingested": w.observations_ingested,
                    "observations_correlated": w.observations_correlated,
                    "events_count": w.events_count,
                    "alerts_count": w.alerts_count,
                    "db_file_size_mb": w.db_file_size_mb,
                    "setup_generation_sec": w.setup_generation_sec,
                    "ingestion_time_sec": w.ingestion_time_sec,
                    "event_correlation_time_sec": w.event_correlation_time_sec,
                    "alert_evaluation_time_sec": w.alert_evaluation_time_sec,
                    "mean_alert_eval_per_event_ms": w.mean_alert_eval_per_event_ms,
                    "total_processing_time_sec": w.total_processing_time_sec,
                    "ingestion_frames_per_sec": w.ingestion_frames_per_sec,
                    "correlation_obs_per_sec": w.correlation_obs_per_sec,
                    "end_to_end_frames_per_sec": w.end_to_end_frames_per_sec,
                    "rss_delta_mb": w.rss_delta_mb,
                    "tracemalloc_peak_mb": w.tracemalloc_peak_mb,
                    "fts5_median_ms": w.fts5_search_latency.median_ms if w.fts5_search_latency else "",
                    "fts5_p95_ms": w.fts5_search_latency.p95_ms if w.fts5_search_latency else "",
                    "structured_median_ms": w.structured_query_latency.median_ms if w.structured_query_latency else "",
                    "structured_p95_ms": w.structured_query_latency.p95_ms if w.structured_query_latency else "",
                    "event_query_median_ms": w.event_query_latency.median_ms if w.event_query_latency else "",
                    "event_query_p95_ms": w.event_query_latency.p95_ms if w.event_query_latency else "",
                    "analyst_retrieval_median_ms": w.analyst_retrieval_latency.median_ms if w.analyst_retrieval_latency else "",
                    "analyst_retrieval_p95_ms": w.analyst_retrieval_latency.p95_ms if w.analyst_retrieval_latency else "",
                    "analyst_e2e_median_ms": w.analyst_end_to_end_latency.median_ms if w.analyst_end_to_end_latency else "",
                    "analyst_e2e_p95_ms": w.analyst_end_to_end_latency.p95_ms if w.analyst_end_to_end_latency else "",
                    "error": w.error or "",
                }
            )

    with qscale_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "scale_frames",
                "setup_mode",
                "observations_indexed",
                "events_indexed",
                "db_file_size_mb",
                "bulk_seed_time_sec",
                "fts5_median_ms",
                "fts5_p95_ms",
                "structured_median_ms",
                "structured_p95_ms",
                "event_query_median_ms",
                "event_query_p95_ms",
                "analyst_retrieval_median_ms",
                "analyst_retrieval_p95_ms",
            ],
        )
        writer.writeheader()
        for q in report.query_scaling:
            writer.writerow(
                {
                    "scale_frames": q.scale_frames,
                    "setup_mode": q.setup_mode,
                    "observations_indexed": q.observations_indexed,
                    "events_indexed": q.events_indexed,
                    "db_file_size_mb": q.db_file_size_mb,
                    "bulk_seed_time_sec": q.bulk_seed_time_sec,
                    "fts5_median_ms": q.fts5_search_latency.median_ms,
                    "fts5_p95_ms": q.fts5_search_latency.p95_ms,
                    "structured_median_ms": q.structured_query_latency.median_ms,
                    "structured_p95_ms": q.structured_query_latency.p95_ms,
                    "event_query_median_ms": q.event_query_latency.median_ms if q.event_query_latency else "",
                    "event_query_p95_ms": q.event_query_latency.p95_ms if q.event_query_latency else "",
                    "analyst_retrieval_median_ms": q.analyst_retrieval_latency.median_ms,
                    "analyst_retrieval_p95_ms": q.analyst_retrieval_latency.p95_ms,
                }
            )

    if report.wal_concurrency is not None:
        wc = report.wal_concurrency
        with wal_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "scale_frames",
                    "journal_mode",
                    "foreign_keys",
                    "synchronous",
                    "busy_timeout_ms",
                    "duration_sec",
                    "reader_threads",
                    "writer_ops_completed",
                    "reader_ops_completed",
                    "lock_errors_count",
                    "peak_wal_size_kb",
                    "checkpoint_pages_log",
                    "checkpoint_pages_checkpointed",
                    "checkpoint_latency_ms",
                    "writer_median_ms",
                    "writer_p95_ms",
                    "reader_median_ms",
                    "reader_p95_ms",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "scale_frames": wc.scale_frames,
                    "journal_mode": wc.journal_mode,
                    "foreign_keys": wc.foreign_keys,
                    "synchronous": wc.synchronous,
                    "busy_timeout_ms": wc.busy_timeout_ms,
                    "duration_sec": wc.duration_sec,
                    "reader_threads": wc.reader_threads,
                    "writer_ops_completed": wc.writer_ops_completed,
                    "reader_ops_completed": wc.reader_ops_completed,
                    "lock_errors_count": wc.lock_errors_count,
                    "peak_wal_size_kb": wc.peak_wal_size_kb,
                    "checkpoint_pages_log": wc.checkpoint_pages_log,
                    "checkpoint_pages_checkpointed": wc.checkpoint_pages_checkpointed,
                    "checkpoint_latency_ms": wc.checkpoint_latency_ms,
                    "writer_median_ms": wc.writer_latency.median_ms,
                    "writer_p95_ms": wc.writer_latency.p95_ms,
                    "reader_median_ms": wc.reader_latency.median_ms,
                    "reader_p95_ms": wc.reader_latency.p95_ms,
                }
            )

    if report.api_endpoints:
        with api_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "scale_frames",
                    "method",
                    "endpoint",
                    "iterations",
                    "status_200_count",
                    "error_count",
                    "mean_ms",
                    "median_ms",
                    "p95_ms",
                    "min_ms",
                    "max_ms",
                ],
            )
            writer.writeheader()
            for ep in report.api_endpoints:
                writer.writerow(
                    {
                        "scale_frames": ep.scale_frames,
                        "method": ep.method,
                        "endpoint": ep.endpoint,
                        "iterations": ep.iterations,
                        "status_200_count": ep.status_200_count,
                        "error_count": ep.error_count,
                        "mean_ms": ep.latency.mean_ms,
                        "median_ms": ep.latency.median_ms,
                        "p95_ms": ep.latency.p95_ms,
                        "min_ms": ep.latency.min_ms,
                        "max_ms": ep.latency.max_ms,
                    }
                )

    out = {"json": json_path, "csv": csv_path, "query_scaling_csv": qscale_csv}
    if wal_csv.exists():
        out["wal_concurrency_csv"] = wal_csv
    if api_csv.exists():
        out["api_latency_csv"] = api_csv
    return out


if __name__ == "__main__":
    rep = run_benchmark_suite()
    out = save_benchmark_results(rep)
    print("Saved benchmark files:", {k: str(v) for k, v in out.items()})
