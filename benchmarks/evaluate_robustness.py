"""Milestone 9 Task 6: Systematic robustness and failure-mode verification harness."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, ValidationError

from backend.app.agents.analyst_agent import SecurityAnalystAgent
from backend.app.agents.summarizer import HierarchicalSummarizer
from backend.app.agents.tools import ReadOnlyAnalystToolkit
from backend.app.config import PROJECT_ROOT, Settings
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.main import create_app
from backend.app.memory.db import DatabaseIntegrityError, db_session
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.text_perceiver import (
    ingest_text_scenario,
    load_text_scenario,
    parse_frame_description,
)
from backend.app.schemas import Frame, PatrolRun, TelemetrySample, UnifiedObservation
from backend.app.telemetry.sync import TelemetrySynchronizer

RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"


class RobustnessCaseResult(BaseModel):
    case_id: str
    category: str
    expected_behavior: str
    actual_behavior: str
    passed: bool
    defect_found: str = ""


class RobustnessReport(BaseModel):
    total_cases: int
    passed_cases: int
    failed_cases: int
    cases: list[RobustnessCaseResult] = Field(default_factory=list)


def run_robustness_suite() -> RobustnessReport:
    """Execute all 13 Milestone 9 robustness & edge-case checks against isolated DBs."""
    results: list[RobustnessCaseResult] = []
    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"

    # 1. Missing telemetry
    with tempfile.TemporaryDirectory() as tmp:
        repo = EventMemoryRepository(Path(tmp) / "r1.db")
        syncer = TelemetrySynchronizer([])
        sync_res = syncer.sync(5.0)
        scen = load_text_scenario(scenarios_dir / "04_person_approaching_restricted.json")
        ing = ingest_text_scenario(repo, scen, run_id="r_miss_tel", telemetry_samples=None)
        corr = TemporalEventCorrelator(repo).process_observations(ing.observations)
        ok = (
            sync_res.telemetry_quality == "missing"
            and sync_res.sample is None
            and all(f.telemetry_quality == "missing" for f in ing.frames)
            and all("missing_telemetry" in e.degradation_flags for e in corr.events)
            and all(e.dna.telemetry.lat is None and e.dna.telemetry.lon is None for e in corr.events)
        )
        results.append(
            RobustnessCaseResult(
                case_id="rob_01_missing_telemetry",
                category="Missing telemetry",
                expected_behavior="Preserve telemetry_quality='missing', null lat/lon, flag missing_telemetry.",
                actual_behavior=(
                    f"sync_quality={sync_res.telemetry_quality}, lat={corr.events[0].dna.telemetry.lat}, "
                    f"flags={corr.events[0].degradation_flags}"
                ),
                passed=ok,
            )
        )

    # 2. Missing timestamps & invalid negative timestamp
    with tempfile.TemporaryDirectory() as tmp:
        repo = EventMemoryRepository(Path(tmp) / "r2.db")
        repo.create_patrol_run(
            PatrolRun(
                run_id="r_no_ts",
                video_path="sim://no_ts",
                video_origin="synthetic_scenario",
                telemetry_origin="none",
                fps_source=1.0,
                fps_analyzed=1.0,
                status="completed",
            )
        )
        repo.create_frame(Frame(frame_id="r_no_ts_f0", run_id="r_no_ts", frame_index=0, timestamp_sec=0.0, wall_ts_utc=None))
        obs = UnifiedObservation(
            observation_id="obs_nots_0",
            run_id="r_no_ts",
            frame_id="r_no_ts_f0",
            timestamp_sec=0.0,
            source_type="text",
            object_label="person",
            zone_id="zone_entrance",
            description="Person standing near gate.",
        )
        repo.add_observations([obs])
        step = TemporalEventCorrelator(repo).process_observation(obs)
        neg_rejected = False
        try:
            Frame(frame_id="bad_f", run_id="r_no_ts", frame_index=1, timestamp_sec=-5.0)
        except ValidationError:
            neg_rejected = True
        ah_eval = next(e for e in step.alert_outcome.evaluations if e.rule_id == "RULE_AFTER_HOURS_ACTIVITY")
        ok = (not ah_eval.triggered) and neg_rejected and step.alert_outcome.alerts_created == []
        results.append(
            RobustnessCaseResult(
                case_id="rob_02_missing_timestamps",
                category="Missing timestamps",
                expected_behavior="No after-hours alert without wall clock or night tag; reject negative timestamp_sec.",
                actual_behavior=f"after_hours_triggered={ah_eval.triggered}, negative_ts_rejected={neg_rejected}",
                passed=ok,
            )
        )

    # 3. Unknown objects
    with tempfile.TemporaryDirectory() as tmp:
        repo = EventMemoryRepository(Path(tmp) / "r3.db")
        scen = load_text_scenario(scenarios_dir / "07_unknown_object_observation.json")
        ing = ingest_text_scenario(repo, scen, run_id="r_unk")
        corr = TemporalEventCorrelator(repo).process_observations(ing.observations)
        ok = (
            corr.alerts_created == []
            and all(e.evidence_quality == "degraded" for e in corr.events)
            and all("unknown_object_present" in e.degradation_flags for e in corr.events)
        )
        results.append(
            RobustnessCaseResult(
                case_id="rob_03_unknown_objects",
                category="Unknown objects",
                expected_behavior="Mark degraded evidence with unknown_object_present and emit 0 false alerts.",
                actual_behavior=f"alerts={len(corr.alerts_created)}, qualities={[e.evidence_quality for e in corr.events]}",
                passed=ok,
            )
        )

    # 4. Empty patrols
    with tempfile.TemporaryDirectory() as tmp:
        dbp = Path(tmp) / "r4.db"
        repo = EventMemoryRepository(dbp)
        repo.create_patrol_run(
            PatrolRun(
                run_id="r_empty",
                video_path="sim://empty",
                video_origin="synthetic_scenario",
                telemetry_origin="none",
                fps_source=1.0,
                fps_analyzed=1.0,
                status="completed",
            )
        )
        sum_res = HierarchicalSummarizer(repo).summarize_patrol("r_empty")
        agent_res = SecurityAnalystAgent(repo, settings=Settings(_env_file=None, GEMINI_API_KEY="")).ask(
            "Summarize this patrol.", run_id="r_empty"
        )
        ok = (
            sum_res is not None
            and sum_res.frames_count == 0
            and sum_res.events_count == 0
            and (not agent_res.has_sufficient_evidence)
            and agent_res.cited_event_ids == []
        )
        results.append(
            RobustnessCaseResult(
                case_id="rob_04_empty_patrols",
                category="Empty patrols",
                expected_behavior="Zero-count summary and insufficient-evidence analyst answer without crash.",
                actual_behavior=f"frames={sum_res.frames_count if sum_res else None}, sufficient={agent_res.has_sufficient_evidence}",
                passed=ok,
            )
        )

    # 5. Duplicate frames
    with tempfile.TemporaryDirectory() as tmp:
        repo = EventMemoryRepository(Path(tmp) / "r5.db")
        repo.create_patrol_run(
            PatrolRun(
                run_id="r_dup",
                video_path="sim://dup",
                video_origin="synthetic_scenario",
                telemetry_origin="none",
                fps_source=1.0,
                fps_analyzed=1.0,
                status="completed",
            )
        )
        repo.create_frame(Frame(frame_id="r_dup_f0", run_id="r_dup", frame_index=0, timestamp_sec=0.0))
        dup_raised = False
        try:
            repo.create_frame(Frame(frame_id="r_dup_f0_alt", run_id="r_dup", frame_index=0, timestamp_sec=1.0))
        except DatabaseIntegrityError:
            dup_raised = True
        frames_now = repo.list_frames("r_dup")
        ok = dup_raised and len(frames_now) == 1
        results.append(
            RobustnessCaseResult(
                case_id="rob_05_duplicate_frames",
                category="Duplicate frames",
                expected_behavior="Enforce UNIQUE(run_id, frame_index) via DatabaseIntegrityError and keep 1 row.",
                actual_behavior=f"integrity_error_raised={dup_raised}, stored_frames={len(frames_now)}",
                passed=ok,
            )
        )

    # 6. Repeated observations & cooldown deduplication
    with tempfile.TemporaryDirectory() as tmp:
        repo = EventMemoryRepository(Path(tmp) / "r6.db")
        scen = load_text_scenario(scenarios_dir / "04_person_approaching_restricted.json")
        ing = ingest_text_scenario(repo, scen, run_id="r_rep_obs")
        corr = TemporalEventCorrelator(repo).process_observations(ing.observations)
        alerts = repo.list_alerts(run_id="r_rep_obs")
        person_evts = [e for e in corr.events if e.primary_class == "person"]
        ok = len(person_evts) == 1 and len(alerts) == 1 and alerts[0].suppressed_count == 2
        results.append(
            RobustnessCaseResult(
                case_id="rob_06_repeated_observations",
                category="Repeated observations",
                expected_behavior="Consolidate 3 person observations into 1 person event, emit 1 alert, suppressed_count=2.",
                actual_behavior=f"total_events={len(corr.events)}, person_events={len(person_evts)}, alerts={len(alerts)}, suppressed={alerts[0].suppressed_count if alerts else None}",
                passed=ok,
            )
        )

    # 7 & 8. Conflicting attributes vs Similar vehicle descriptions
    with tempfile.TemporaryDirectory() as tmp:
        repo = EventMemoryRepository(Path(tmp) / "r78.db")
        correlator = TemporalEventCorrelator(repo)
        scen_a = load_text_scenario(scenarios_dir / "05_repeated_similar_vehicle.json")
        ing_a = ingest_text_scenario(repo, scen_a, run_id="r_veh_a")
        correlator.process_observations(ing_a.observations)

        # Conflicting vehicle (White vs Black Ford F-150)
        repo.create_patrol_run(
            PatrolRun(
                run_id="r_veh_diff",
                video_path="sim://veh_diff",
                video_origin="synthetic_scenario",
                telemetry_origin="none",
                fps_source=1.0,
                fps_analyzed=1.0,
                status="completed",
            )
        )
        repo.create_frame(Frame(frame_id="r_veh_diff_f0", run_id="r_veh_diff", frame_index=0, timestamp_sec=0.0))
        obs_diff = UnifiedObservation(
            observation_id="obs_veh_diff_0",
            run_id="r_veh_diff",
            frame_id="r_veh_diff_f0",
            timestamp_sec=0.0,
            source_type="text",
            object_label="truck",
            color="white",
            vehicle_make_model="Ford F-150",
            zone_id="zone_entrance",
            description="White Ford F-150 pickup truck near main entrance.",
        )
        repo.add_observations([obs_diff])
        step_diff = correlator.process_observation(obs_diff)
        conflict_ok = (
            step_diff.entity_result.candidate_matches == []
            and all(a.rule_id != "RULE_REPEAT_ENTRY" for a in step_diff.alert_outcome.alerts_created)
        )
        results.append(
            RobustnessCaseResult(
                case_id="rob_07_conflicting_attributes",
                category="Conflicting object attributes",
                expected_behavior="Color conflict blocks entity candidate linking and RULE_REPEAT_ENTRY.",
                actual_behavior=f"candidates={len(step_diff.entity_result.candidate_matches)}, alerts={len(step_diff.alert_outcome.alerts_created)}",
                passed=conflict_ok,
            )
        )

        # Similar non-conflicting vehicle (05b Black Ford F-150)
        scen_b = load_text_scenario(scenarios_dir / "05b_repeated_similar_vehicle_followup.json")
        ing_b = ingest_text_scenario(repo, scen_b, run_id="r_veh_sim")
        corr_b = correlator.process_observations(ing_b.observations)
        cand = [cm for ev in corr_b.events for cm in ev.dna.candidate_matches]
        sim_ok = len(cand) >= 1 and all(cm.is_identity_verified is False for cm in cand)
        results.append(
            RobustnessCaseResult(
                case_id="rob_08_similar_vehicles",
                category="Similar vehicle descriptions",
                expected_behavior="Link similar Black Ford F-150 as candidate_historical_match with is_identity_verified=False.",
                actual_behavior=f"candidate_matches={len(cand)}, verified_flags={[cm.is_identity_verified for cm in cand]}",
                passed=sim_ok,
            )
        )

    # 9, 10, 11, 12 via isolated FastAPI TestClient
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cfg = Settings(
            _env_file=None,
            db_path=tmp_path / "api_rob.db",
            artifacts_dir=tmp_path / "artifacts",
            simulated_dir=PROJECT_ROOT / "data" / "simulated",
            GEMINI_API_KEY="",
        )
        app = create_app(cfg, scenarios_dir=scenarios_dir)
        with TestClient(app) as client:
            svc = app.state.services
            # Create visual run with missing frame file path
            svc.repo.create_patrol_run(
                PatrolRun(
                    run_id="r_miss_img",
                    video_path="sim://miss_img.mp4",
                    video_origin="observed_video",
                    telemetry_origin="none",
                    fps_source=1.0,
                    fps_analyzed=1.0,
                    status="completed",
                )
            )
            svc.repo.create_frame(
                Frame(
                    frame_id="r_miss_img_f00000",
                    run_id="r_miss_img",
                    frame_index=0,
                    timestamp_sec=0.0,
                    keyframe_path=str(tmp_path / "does_not_exist.jpg"),
                )
            )

            # 9. Missing frame images & traversal check
            frames_resp = client.get("/api/patrols/r_miss_img/frames")
            art_404 = client.get("/api/artifacts/frames/r_miss_img/does_not_exist.jpg")
            art_400 = client.get("/api/artifacts/frames/r_miss_img/..bad.jpg")
            miss_img_ok = (
                frames_resp.status_code == 200
                and frames_resp.json()[0]["frame_image_url"] is None
                and art_404.status_code == 404
                and art_400.status_code == 400
            )
            results.append(
                RobustnessCaseResult(
                    case_id="rob_09_missing_frame_images",
                    category="Missing frame images",
                    expected_behavior="frame_image_url=None when file absent; artifact GET returns 404/400 safely.",
                    actual_behavior=f"url={frames_resp.json()[0]['frame_image_url']}, miss_code={art_404.status_code}, trav_code={art_400.status_code}",
                    passed=miss_img_ok,
                )
            )

            # 10. Invalid search filters
            inv_api = client.get("/api/patrols/r_miss_img/observations?start_ts_sec=50&end_ts_sec=10")
            toolkit_err = False
            try:
                ReadOnlyAnalystToolkit(svc.repo).search_frames(start_ts_sec=50.0, end_ts_sec=10.0)
            except ValidationError:
                toolkit_err = True
            inv_ok = inv_api.status_code == 422 and toolkit_err
            results.append(
                RobustnessCaseResult(
                    case_id="rob_10_invalid_search_filters",
                    category="Invalid search filters",
                    expected_behavior="API returns HTTP 422 and toolkit raises ValidationError for end_ts_sec < start_ts_sec.",
                    actual_behavior=f"api_status={inv_api.status_code}, toolkit_validation_error={toolkit_err}",
                    passed=inv_ok,
                )
            )

            # 11. Empty FTS5 results & special punctuation FTS5 queries
            fts_miss = client.get("/api/patrols/r_miss_img/observations?q=zzz_nonexistent_token_999")
            fts_punct = svc.repo.search_observations_fts("!@#$%^&*() NOT OR")
            fts_ok = fts_miss.status_code == 200 and fts_miss.json() == [] and isinstance(fts_punct, list)
            results.append(
                RobustnessCaseResult(
                    case_id="rob_11_empty_and_special_fts5",
                    category="Empty FTS5 results",
                    expected_behavior="Return [] for unmatched terms and avoid FTS5 syntax errors on operators/punctuation.",
                    actual_behavior=f"miss_status={fts_miss.status_code}, miss_len={len(fts_miss.json())}, punct_type={type(fts_punct).__name__}",
                    passed=fts_ok,
                )
            )

            # 12. Invalid or unknown patrol IDs
            unk_patrol = client.get("/api/patrols/unknown_patrol_xyz")
            unk_summary = client.post("/api/analyst/summary", json={"run_id": "unknown_patrol_xyz"})
            unk_event = client.get("/api/events/evt_unknown_xyz")
            unk_ok = (
                unk_patrol.status_code == 404
                and unk_summary.status_code == 404
                and unk_event.status_code == 404
            )
            results.append(
                RobustnessCaseResult(
                    case_id="rob_12_unknown_patrol_and_event_ids",
                    category="Invalid or unknown patrol IDs",
                    expected_behavior="Return clean HTTP 404 across patrol detail, analyst summary, and event detail.",
                    actual_behavior=f"codes={[unk_patrol.status_code, unk_summary.status_code, unk_event.status_code]}",
                    passed=unk_ok,
                )
            )

    # 13. Database transaction rollback on FK / integrity failure
    with tempfile.TemporaryDirectory() as tmp:
        dbp = Path(tmp) / "r13_tx.db"
        repo = EventMemoryRepository(dbp)
        repo.create_patrol_run(
            PatrolRun(
                run_id="r_tx_ok",
                video_path="sim://tx",
                video_origin="synthetic_scenario",
                telemetry_origin="none",
                fps_source=1.0,
                fps_analyzed=1.0,
                status="completed",
            )
        )
        rolled_back = False
        try:
            with db_session(dbp) as conn:
                conn.execute(
                    """
                    INSERT INTO patrol_runs (
                        run_id, video_path, video_origin, telemetry_origin,
                        fps_source, fps_analyzed, started_at, status, pipeline_metrics_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("r_tx_partial", "sim://p", "synthetic_scenario", "none", 1.0, 1.0, "2026-12-01T00:00:00+00:00", "running", "{}"),
                )
                # Trigger FK violation referencing nonexistent patrol_run
                conn.execute(
                    """
                    INSERT INTO frames (
                        frame_id, run_id, frame_index, timestamp_sec, telemetry_quality
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    ("bad_fk_frame", "nonexistent_parent_run", 0, 0.0, "missing"),
                )
        except DatabaseIntegrityError:
            rolled_back = True
        runs_after = [r.run_id for r in repo.list_patrol_runs(limit=20)]
        tx_ok = rolled_back and ("r_tx_partial" not in runs_after) and ("r_tx_ok" in runs_after)
        results.append(
            RobustnessCaseResult(
                case_id="rob_13_db_transaction_rollback",
                category="Database transaction failure",
                expected_behavior="Raise DatabaseIntegrityError on mid-transaction FK error and roll back partial insert.",
                actual_behavior=f"integrity_err={rolled_back}, runs_after={runs_after}",
                passed=tx_ok,
            )
        )

    # 14. Consecutive slow-FPS continuous presence (09_vehicle_loitering_entrance) must not inflate visits
    with tempfile.TemporaryDirectory() as tmp:
        repo = EventMemoryRepository(Path(tmp) / "r14_consec.db")
        scen = load_text_scenario(scenarios_dir / "09_vehicle_loitering_entrance.json")
        ing = ingest_text_scenario(repo, scen, run_id="r_consec")
        corr = TemporalEventCorrelator(repo).process_observations(ing.observations)
        alerts = repo.list_alerts(run_id="r_consec")
        entities = repo.list_entities(limit=50)
        ok = (
            len(alerts) == 1
            and alerts[0].rule_id == "RULE_LOITERING"
            and all(e.visit_count == 1 for e in entities)
        )
        results.append(
            RobustnessCaseResult(
                case_id="rob_14_consecutive_observations",
                category="Consecutive observations",
                expected_behavior="65s continuous stationary frames keep visit_count=1 and emit 1 RULE_LOITERING alert only.",
                actual_behavior=f"alerts={len(alerts)} ({[a.rule_id for a in alerts]}), visits={[e.visit_count for e in entities]}",
                passed=ok,
            )
        )

    # 15. Genuine departure & return within one patrol triggers RULE_REPEAT_ENTRY cleanly
    with tempfile.TemporaryDirectory() as tmp:
        repo = EventMemoryRepository(Path(tmp) / "r15_dep_ret.db")
        repo.create_patrol_run(
            PatrolRun(
                run_id="r_dep_ret",
                video_path="sim://dep_ret.avi",
                video_origin="observed_video",
                telemetry_origin="none",
                fps_source=1.0,
                fps_analyzed=1.0,
                status="completed",
            )
        )
        for idx, ts in enumerate((0.0, 10.0, 75.0)):
            repo.create_frame(Frame(frame_id=f"r_dep_ret_f{idx:05d}", run_id="r_dep_ret", frame_index=idx, timestamp_sec=ts))
        obs_seq = [
            UnifiedObservation(
                observation_id="obs_dr_0",
                run_id="r_dep_ret",
                frame_id="r_dep_ret_f00000",
                timestamp_sec=0.0,
                source_type="text",
                object_label="car",
                color="silver",
                vehicle_make_model="Honda Civic",
                attributes={"activity": "entering", "vehicle_type": "sedan"},
                zone_id="zone_garage",
                description="Silver Honda Civic sedan entering garage.",
            ),
            UnifiedObservation(
                observation_id="obs_dr_1",
                run_id="r_dep_ret",
                frame_id="r_dep_ret_f00001",
                timestamp_sec=10.0,
                source_type="text",
                object_label="car",
                color="silver",
                vehicle_make_model="Honda Civic",
                attributes={"activity": "leaving", "vehicle_type": "sedan"},
                zone_id="zone_garage",
                description="Silver Honda Civic sedan leaving garage.",
            ),
            UnifiedObservation(
                observation_id="obs_dr_2",
                run_id="r_dep_ret",
                frame_id="r_dep_ret_f00002",
                timestamp_sec=75.0,
                source_type="text",
                object_label="car",
                color="silver",
                vehicle_make_model="Honda Civic",
                attributes={"activity": "approaching", "vehicle_type": "sedan"},
                zone_id="zone_garage",
                description="Silver Honda Civic sedan approaching garage.",
            ),
        ]
        repo.add_observations(obs_seq)
        corr = TemporalEventCorrelator(repo).process_observations(obs_seq)
        rep_alerts = [a for a in corr.alerts_created if a.rule_id == "RULE_REPEAT_ENTRY"]
        ok = len(rep_alerts) == 1 and rep_alerts[0].rule_trace["observed"]["visit_count"] == 2
        results.append(
            RobustnessCaseResult(
                case_id="rob_15_genuine_departure_return",
                category="Genuine departure and return",
                expected_behavior="Departure followed by re-appearance increments visit_count=2 and emits RULE_REPEAT_ENTRY.",
                actual_behavior=f"repeat_alerts={len(rep_alerts)}, visit_count={rep_alerts[0].rule_trace['observed']['visit_count'] if rep_alerts else None}",
                passed=ok,
            )
        )

    # 16. Public-zone activity excluded & repeated scenario execution remains isolated/reproducible
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cfg = Settings(
            _env_file=None,
            db_path=tmp_path / "api_rep_scen.db",
            artifacts_dir=tmp_path / "artifacts",
            simulated_dir=PROJECT_ROOT / "data" / "simulated",
            GEMINI_API_KEY="",
        )
        app = create_app(cfg, scenarios_dir=scenarios_dir)
        with TestClient(app) as client:
            r1 = client.post("/api/scenarios/01_normal_daytime_patrol/run", json={}).json()
            r2 = client.post("/api/scenarios/01_normal_daytime_patrol/run", json={}).json()
            r_a = client.post("/api/scenarios/05_repeated_similar_vehicle/run", json={}).json()
            r_b = client.post("/api/scenarios/05b_repeated_similar_vehicle_followup/run", json={}).json()
            dash = client.get("/api/dashboard/summary").json()
            ok = (
                r1["run"]["run_id"] != r2["run"]["run_id"]
                and r1["alerts_created_count"] == 0
                and r2["alerts_created_count"] == 0
                and r_a["alerts_created_count"] == 0
                and r_b["alerts_created_count"] == 0
                and dash["total_alerts"] == 0
            )
            results.append(
                RobustnessCaseResult(
                    case_id="rob_16_public_zone_and_repeated_scenario_runs",
                    category="Public-zone activity & repeated scenario execution",
                    expected_behavior="Repeated normal scenario runs and loading_bay->entrance vehicle patrols emit 0 repeat alerts.",
                    actual_behavior=f"run_ids_unique={r1['run']['run_id'] != r2['run']['run_id']}, bay_to_ent_alerts={r_b['alerts_created_count']}, total_alerts={dash['total_alerts']}",
                    passed=ok,
                )
            )

    # 17. Paraphrased descriptions preserve entity/zone mapping
    p1 = parse_frame_description("White box truck paused outside cargo dock.", frame_id="rp1", run_id="rrp", timestamp_sec=0.0)[0]
    p2 = parse_frame_description("Pedestrian wearing a red jacket strolling beside gatehouse.", frame_id="rp2", run_id="rrp", timestamp_sec=5.0)[0]
    ok_17 = (
        p1.object_label == "truck"
        and p1.color == "white"
        and p1.zone_id == "zone_loading_bay"
        and p2.object_label == "person"
        and p2.color == "red"
        and p2.zone_id == "zone_entrance"
    )
    results.append(
        RobustnessCaseResult(
            case_id="rob_17_paraphrased_descriptions",
            category="Paraphrased descriptions",
            expected_behavior="Synonyms ('box truck'/'cargo dock', 'pedestrian'/'gatehouse') normalize consistently.",
            actual_behavior=f"p1=({p1.object_label},{p1.color},{p1.zone_id}), p2=({p2.object_label},{p2.color},{p2.zone_id})",
            passed=ok_17,
        )
    )

    # 18. Missing attributes never fabricate color or make/model
    m_obs = parse_frame_description("Someone seen near entrance.", frame_id="rm1", run_id="rrm", timestamp_sec=0.0)[0]
    ok_18 = (
        m_obs.object_label == "person"
        and m_obs.color is None
        and m_obs.vehicle_make_model is None
        and len(m_obs.uncertainty_notes) >= 1
    )
    results.append(
        RobustnessCaseResult(
            case_id="rob_18_missing_attributes",
            category="Missing attributes",
            expected_behavior="Leave color/make_model as None and preserve uncertainty_notes when unstated.",
            actual_behavior=f"label={m_obs.object_label}, color={m_obs.color}, make_model={m_obs.vehicle_make_model}, notes={len(m_obs.uncertainty_notes)}",
            passed=ok_18,
        )
    )

    # 19. Out-of-order telemetry and observation timestamps sort chronologically
    with tempfile.TemporaryDirectory() as tmp:
        repo = EventMemoryRepository(Path(tmp) / "r19_ooo.db")
        repo.create_patrol_run(
            PatrolRun(
                run_id="r_ooo",
                video_path="sim://ooo",
                video_origin="synthetic_scenario",
                telemetry_origin="simulated_telemetry",
                fps_source=1.0,
                fps_analyzed=1.0,
                status="completed",
            )
        )
        ooo_samples = repo.add_telemetry_samples(
            [
                TelemetrySample(run_id="r_ooo", timestamp_sec=20.0, lat=12.9718, lon=77.5948, alt_m=30.0, camera_zone_hint="zone_restricted_yard", data_origin="simulated_telemetry"),
                TelemetrySample(run_id="r_ooo", timestamp_sec=0.0, lat=12.9716, lon=77.5946, alt_m=30.0, camera_zone_hint="zone_restricted_yard", data_origin="simulated_telemetry"),
                TelemetrySample(run_id="r_ooo", timestamp_sec=10.0, lat=12.9717, lon=77.5947, alt_m=30.0, camera_zone_hint="zone_restricted_yard", data_origin="simulated_telemetry"),
            ]
        )
        sync_ooo = TelemetrySynchronizer(ooo_samples).sync(10.0)
        for idx, ts in ((2, 20.0), (0, 0.0), (1, 10.0)):
            repo.create_frame(Frame(frame_id=f"r_ooo_f{idx}", run_id="r_ooo", frame_index=idx, timestamp_sec=ts, telemetry_quality="matched"))
        ooo_obs = [
            UnifiedObservation(observation_id="ooo_2", run_id="r_ooo", frame_id="r_ooo_f2", timestamp_sec=20.0, source_type="text", object_label="person", zone_id="zone_restricted_yard", description="Person still in yard."),
            UnifiedObservation(observation_id="ooo_0", run_id="r_ooo", frame_id="r_ooo_f0", timestamp_sec=0.0, source_type="text", object_label="person", zone_id="zone_restricted_yard", description="Person enters yard."),
            UnifiedObservation(observation_id="ooo_1", run_id="r_ooo", frame_id="r_ooo_f1", timestamp_sec=10.0, source_type="text", object_label="person", zone_id="zone_restricted_yard", description="Person stands in yard."),
        ]
        repo.add_observations(ooo_obs)
        corr_ooo = TemporalEventCorrelator(repo).process_observations(ooo_obs)
        evt_ooo = corr_ooo.events[0]
        ok_19 = (
            sync_ooo.telemetry_quality == "matched"
            and sync_ooo.sample_timestamp_sec == 10.0
            and evt_ooo.start_ts_sec == 0.0
            and evt_ooo.end_ts_sec == 20.0
            and len(corr_ooo.alerts_created) == 1
            and corr_ooo.alerts_created[0].rule_id == "RULE_RESTRICTED_ZONE_ENTRY"
        )
        results.append(
            RobustnessCaseResult(
                case_id="rob_19_out_of_order_timestamps",
                category="Out-of-order timestamps",
                expected_behavior="Sort out-of-order telemetry and observations chronologically with 0.0..20.0 window.",
                actual_behavior=f"sync_ts={sync_ooo.sample_timestamp_sec}, event_window=({evt_ooo.start_ts_sec},{evt_ooo.end_ts_sec}), alerts={len(corr_ooo.alerts_created)}",
                passed=ok_19,
            )
        )

    # 20. Stale telemetry flags stale quality without false escalation
    stale_samples = [
        TelemetrySample(sample_id=1, run_id="r_stale", timestamp_sec=0.0, lat=12.9716, lon=77.5946, alt_m=30.0, camera_zone_hint="zone_entrance", data_origin="simulated_telemetry")
    ]
    stale_res = TelemetrySynchronizer(
        stale_samples,
        exact_match_tolerance_sec=0.5,
        max_sync_delta_sec=2.0,
        stale_tolerance_sec=6.0,
    ).sync(4.5)
    miss_res = TelemetrySynchronizer(
        stale_samples,
        exact_match_tolerance_sec=0.5,
        max_sync_delta_sec=2.0,
        stale_tolerance_sec=6.0,
    ).sync(10.0)
    ok_20 = (
        stale_res.telemetry_quality == "stale"
        and stale_res.sync_delta_sec == 4.5
        and miss_res.telemetry_quality == "missing"
        and miss_res.sample is None
    )
    results.append(
        RobustnessCaseResult(
            case_id="rob_20_stale_telemetry",
            category="Stale telemetry",
            expected_behavior="Classify delta in (max_sync_delta, stale_tolerance] as 'stale' and >stale_tolerance as 'missing'.",
            actual_behavior=f"delta_4.5={stale_res.telemetry_quality}, delta_10.0={miss_res.telemetry_quality}",
            passed=ok_20,
        )
    )

    passed_cnt = sum(1 for r in results if r.passed)
    return RobustnessReport(
        total_cases=len(results),
        passed_cases=passed_cnt,
        failed_cases=len(results) - passed_cnt,
        cases=results,
    )


def save_robustness_results(
    report: RobustnessReport,
    output_dir: Path = RESULTS_DIR,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "robustness_results.json"
    csv_path = output_dir / "robustness_results.csv"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["case_id", "category", "expected_behavior", "actual_behavior", "passed", "defect_found"],
        )
        writer.writeheader()
        for c in report.cases:
            writer.writerow(c.model_dump())
    return {"json": json_path, "csv": csv_path}


if __name__ == "__main__":
    rep = run_robustness_suite()
    paths = save_robustness_results(rep)
    print(f"Robustness suite: {rep.passed_cases}/{rep.total_cases} passed, {rep.failed_cases} failed")
    for c in rep.cases:
        flag = "PASS" if c.passed else "FAIL"
        print(f"  [{flag}] {c.case_id} ({c.category}): {c.actual_behavior}")
    print("Saved:", {k: str(v) for k, v in paths.items()})
