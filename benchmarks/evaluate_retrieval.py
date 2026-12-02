"""Cross-domain frame indexing & FTS5 retrieval evaluation with ground-truth precision/recall."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from typing import Optional

from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from backend.app.agents.tools import ReadOnlyAnalystToolkit
from backend.app.config import PROJECT_ROOT, Settings
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.main import create_app
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.unified import visual_to_unified_observations
from backend.app.schemas import Detection, Frame, PatrolRun, UnifiedObservation

RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"


class RetrievalCaseResult(BaseModel):
    case_id: str
    query_type: str
    query_input: str
    expected_evidence_ids: list[str] = Field(default_factory=list)
    returned_evidence_ids: list[str] = Field(default_factory=list)
    tp: int = 0
    fp: int = 0
    fn: int = 0
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    expected_min_hits: Optional[int] = None
    expected_exact_hits: Optional[int] = None
    actual_hits: int
    metadata_complete: bool = True
    no_error: bool
    passed: bool
    details: str = ""


class RetrievalEvaluationReport(BaseModel):
    total_cases: int
    passed_cases: int
    failed_cases: int
    micro_tp: int = 0
    micro_fp: int = 0
    micro_fn: int = 0
    micro_precision: Optional[float] = None
    micro_recall: Optional[float] = None
    micro_f1: Optional[float] = None
    f150_equivalence_verified: bool = False
    cross_domain_verified: bool = False
    cases: list[RetrievalCaseResult] = Field(default_factory=list)


def _compute_set_metrics(
    expected_ids: list[str],
    returned_ids: list[str],
) -> tuple[int, int, int, Optional[float], Optional[float], Optional[float]]:
    exp_set = set(expected_ids)
    ret_set = set(returned_ids)
    tp = len(exp_set & ret_set)
    fp = len(ret_set - exp_set)
    fn = len(exp_set - ret_set)
    precision: Optional[float] = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall: Optional[float] = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0.0:
        f1: Optional[float] = round((2.0 * precision * recall) / (precision + recall), 4)
    else:
        f1 = None
    return tp, fp, fn, precision, recall, f1


def _has_required_frame_fields(results: list[dict[str, object]]) -> bool:
    for item in results:
        if not item.get("frame_id") or not item.get("run_id"):
            return False
        if item.get("timestamp_sec") is None or not item.get("object_label"):
            return False
        if "zone_id" not in item or "description" not in item:
            return False
        ev_ref = item.get("evidence_reference")
        if not isinstance(ev_ref, dict) or not ev_ref.get("observation_id") or not ev_ref.get("frame_id"):
            return False
    return True


def evaluate_frame_retrieval() -> RetrievalEvaluationReport:
    """Evaluate cross-domain (visual + text) frame & event search with exact expected evidence sets."""
    results: list[RetrievalCaseResult] = []
    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cfg = Settings(
            _env_file=None,
            db_path=tmp_path / "retrieval_eval.db",
            artifacts_dir=tmp_path / "artifacts",
            simulated_dir=PROJECT_ROOT / "data" / "simulated",
            GEMINI_API_KEY="",
        )
        app = create_app(cfg, scenarios_dir=scenarios_dir)
        with TestClient(app) as client:
            # Ingest canonical + evaluation scenarios via API
            client.post("/api/scenarios/02_f150_repeat_entry/run", json={"run_id": "ret_f150_yaml"})
            client.post("/api/scenarios/03_vehicle_remaining_entrance/run", json={"run_id": "ret_03"})
            client.post("/api/scenarios/04_person_approaching_restricted/run", json={"run_id": "ret_04"})
            client.post("/api/scenarios/05_repeated_similar_vehicle/run", json={"run_id": "ret_05"})
            client.post("/api/scenarios/09_vehicle_loitering_entrance/run", json={"run_id": "ret_09"})

            repo: EventMemoryRepository = app.state.services.repo
            correlator: TemporalEventCorrelator = TemporalEventCorrelator(
                repo,
                zone_manager=app.state.services.zone_manager,
            )
            toolkit = ReadOnlyAnalystToolkit(repo)

            # Add one patrol storing unhyphenated "Blue Ford F150"
            repo.create_patrol_run(
                PatrolRun(
                    run_id="ret_f150_nohyphen",
                    video_path="sim://f150_nohyphen",
                    video_origin="synthetic_scenario",
                    telemetry_origin="none",
                    fps_source=1.0,
                    fps_analyzed=1.0,
                    status="completed",
                )
            )
            repo.create_frame(
                Frame(
                    frame_id="ret_f150_nohyphen_f00000",
                    run_id="ret_f150_nohyphen",
                    frame_index=0,
                    timestamp_sec=0.0,
                )
            )
            obs_nohyphen = UnifiedObservation(
                observation_id="obs_f150_nohyphen",
                run_id="ret_f150_nohyphen",
                frame_id="ret_f150_nohyphen_f00000",
                timestamp_sec=0.0,
                source_type="text",
                object_label="truck",
                color="blue",
                vehicle_make_model="Ford F150",
                zone_id="zone_entrance",
                description="Blue Ford F150 pickup parked at main entrance.",
            )
            repo.add_observations([obs_nohyphen])
            correlator.process_observations([obs_nohyphen])

            # Add one visual-domain patrol (YOLO detections adapted to UnifiedObservations)
            repo.create_patrol_run(
                PatrolRun(
                    run_id="ret_visual_cam",
                    video_path="sim://visual_clip.avi",
                    video_origin="observed_video",
                    telemetry_origin="none",
                    fps_source=2.0,
                    fps_analyzed=2.0,
                    status="completed",
                )
            )
            vis_frames = [
                repo.create_frame(
                    Frame(
                        frame_id="ret_visual_cam_f000000",
                        run_id="ret_visual_cam",
                        frame_index=0,
                        timestamp_sec=10.0,
                        width=640,
                        height=480,
                    )
                ),
                repo.create_frame(
                    Frame(
                        frame_id="ret_visual_cam_f000001",
                        run_id="ret_visual_cam",
                        frame_index=1,
                        timestamp_sec=20.0,
                        width=640,
                        height=480,
                    )
                ),
            ]
            vis_dets = {
                "ret_visual_cam_f000000": [
                    Detection(
                        detection_id="det_vis_truck_1",
                        frame_id="ret_visual_cam_f000000",
                        run_id="ret_visual_cam",
                        tracker_id=1,
                        class_name="truck",
                        confidence=0.89,
                        confidence_tier="high",
                        x1=0.10,
                        y1=0.70,
                        x2=0.30,
                        y2=0.90,
                        zone_id="zone_loading_bay",
                    )
                ],
                "ret_visual_cam_f000001": [
                    Detection(
                        detection_id="det_vis_person_2",
                        frame_id="ret_visual_cam_f000001",
                        run_id="ret_visual_cam",
                        tracker_id=2,
                        class_name="person",
                        confidence=0.84,
                        confidence_tier="high",
                        x1=0.55,
                        y1=0.40,
                        x2=0.65,
                        y2=0.85,
                        zone_id="zone_entrance",
                    )
                ],
            }
            repo.add_detections([det for dets in vis_dets.values() for det in dets])
            vis_obs = visual_to_unified_observations(vis_frames, vis_dets)
            repo.add_observations(vis_obs)
            correlator.process_observations(vis_obs)

            # Build authoritative ground-truth expected observation sets directly from stored rows
            all_obs = repo.list_observations(limit=500)
            all_events = repo.list_events(limit=500)

            exp_f150_obs = [
                o.observation_id
                for o in all_obs
                if "f150" in o.description.lower()
                or "f-150" in o.description.lower()
                or (o.vehicle_make_model and "150" in o.vehicle_make_model)
            ]
            exp_ford_f150_obs = [
                o.observation_id
                for o in all_obs
                if "ford" in (o.description + " " + (o.vehicle_make_model or "")).lower()
                and ("f150" in (o.description + " " + (o.vehicle_make_model or "")).lower()
                     or "f-150" in (o.description + " " + (o.vehicle_make_model or "")).lower())
            ]
            exp_blue_ford_f150_obs = [
                o.observation_id
                for o in all_obs
                if o.observation_id in exp_ford_f150_obs and o.color == "blue"
            ]
            exp_all_truck_obs = [o.observation_id for o in all_obs if o.object_label == "truck"]
            exp_all_truck_events = [e.event_id for e in all_events if e.primary_class == "truck"]
            exp_truck_fts_events = [
                e.event_id
                for e in all_events
                if "truck"
                in (
                    f"{e.primary_class} {e.summary_text} "
                    f"{e.dna.vlm_context.scene_summary} "
                    f"{e.dna.vlm_context.observed_activity} "
                    f"{' '.join(e.dna.vlm_context.salient_attributes)}"
                ).lower()
            ]
            exp_tw_ret09 = [
                o.observation_id
                for o in all_obs
                if o.run_id == "ret_09" and 60.0 <= o.timestamp_sec <= 200.0
            ]
            exp_truck_entrance_ret03 = [
                o.observation_id
                for o in all_obs
                if o.run_id == "ret_03"
                and o.object_label == "truck"
                and o.zone_id == "zone_entrance"
            ]
            exp_dark_hoodie_obs = [
                o.observation_id for o in all_obs if "dark hoodie" in o.description.lower()
            ]
            exp_cross_domain_truck_obs = [
                o.observation_id for o in all_obs if o.object_label == "truck"
            ]

            def record_frame_case(
                case_id: str,
                query_type: str,
                query_input: str,
                expected_ids: list[str],
                tool_res: dict[str, object],
                *,
                require_perfect: bool = True,
                extra_check: bool = True,
                extra_note: str = "",
            ) -> None:
                ret_ids = list(tool_res.get("observation_ids", []))
                res_rows = list(tool_res.get("results", []))
                meta_ok = _has_required_frame_fields(res_rows)
                tp, fp, fn, prec, rec, f1 = _compute_set_metrics(expected_ids, ret_ids)
                exact_ok = (tp == len(expected_ids) and fp == 0 and fn == 0) if require_perfect else (fp == 0)
                results.append(
                    RetrievalCaseResult(
                        case_id=case_id,
                        query_type=query_type,
                        query_input=query_input,
                        expected_evidence_ids=sorted(expected_ids),
                        returned_evidence_ids=sorted(ret_ids),
                        tp=tp,
                        fp=fp,
                        fn=fn,
                        precision=prec,
                        recall=rec,
                        f1=f1,
                        expected_exact_hits=len(expected_ids),
                        actual_hits=len(ret_ids),
                        metadata_complete=meta_ok,
                        no_error=True,
                        passed=bool(meta_ok and exact_ok and extra_check),
                        details=extra_note,
                    )
                )

            # 1. Search F150
            res_f150 = toolkit.search_frames(query="F150", limit=100)
            record_frame_case(
                "ret_01_f150",
                "alphanumeric_equivalence",
                "query='F150'",
                exp_f150_obs,
                res_f150,
            )

            # 2. Search F-150 (must equal F150)
            res_f_150 = toolkit.search_frames(query="F-150", limit=100)
            f150_eq = (
                res_f150["observation_ids"] == res_f_150["observation_ids"]
                and res_f150["frame_ids"] == res_f_150["frame_ids"]
            )
            record_frame_case(
                "ret_02_f_150",
                "alphanumeric_equivalence",
                "query='F-150'",
                exp_f150_obs,
                res_f_150,
                extra_check=f150_eq,
                extra_note=f"f150_eq={f150_eq}",
            )

            # 3. Search Ford F150
            res_ford_f150 = toolkit.search_frames(query="Ford F150", limit=100)
            record_frame_case(
                "ret_03_ford_f150",
                "multi_term_alphanumeric",
                "query='Ford F150'",
                exp_ford_f150_obs,
                res_ford_f150,
            )

            # 4. Search blue Ford F150
            res_blue_f150 = toolkit.search_frames(query="blue Ford F150", limit=100)
            record_frame_case(
                "ret_04_blue_ford_f150",
                "attribute_filtered_fts",
                "query='blue Ford F150'",
                exp_blue_ford_f150_obs,
                res_blue_f150,
            )

            # 5a. Search all truck events (structured primary_class filter excludes person co-occurrence)
            ev_trucks = toolkit.query_events(primary_class="truck", limit=100)
            ev_ret_ids = list(ev_trucks["event_ids"])
            tp_e, fp_e, fn_e, prec_e, rec_e, f1_e = _compute_set_metrics(exp_all_truck_events, ev_ret_ids)
            results.append(
                RetrievalCaseResult(
                    case_id="ret_05_all_truck_events",
                    query_type="event_class_filter",
                    query_input="query_events(primary_class='truck')",
                    expected_evidence_ids=sorted(exp_all_truck_events),
                    returned_evidence_ids=sorted(ev_ret_ids),
                    tp=tp_e,
                    fp=fp_e,
                    fn=fn_e,
                    precision=prec_e,
                    recall=rec_e,
                    f1=f1_e,
                    expected_exact_hits=len(exp_all_truck_events),
                    actual_hits=len(ev_ret_ids),
                    metadata_complete=True,
                    no_error=True,
                    passed=(tp_e == len(exp_all_truck_events) and fp_e == 0 and fn_e == 0),
                )
            )

            # 5c. FTS keyword search for 'truck' across event summaries (includes person-approaches-truck context)
            ev_trucks_fts = toolkit.query_events(query="truck", limit=100)
            ev_fts_ids = list(ev_trucks_fts["event_ids"])
            tp_ef, fp_ef, fn_ef, prec_ef, rec_ef, f1_ef = _compute_set_metrics(exp_truck_fts_events, ev_fts_ids)
            cooccurring_ids = sorted(set(exp_truck_fts_events) - set(exp_all_truck_events))
            results.append(
                RetrievalCaseResult(
                    case_id="ret_05c_truck_fts_keyword",
                    query_type="event_fts",
                    query_input="query_events(query='truck')",
                    expected_evidence_ids=sorted(exp_truck_fts_events),
                    returned_evidence_ids=sorted(ev_fts_ids),
                    tp=tp_ef,
                    fp=fp_ef,
                    fn=fn_ef,
                    precision=prec_ef,
                    recall=rec_ef,
                    f1=f1_ef,
                    expected_exact_hits=len(exp_truck_fts_events),
                    actual_hits=len(ev_fts_ids),
                    metadata_complete=True,
                    no_error=True,
                    passed=(tp_ef == len(exp_truck_fts_events) and fp_ef == 0 and fn_ef == 0),
                    details=f"includes_text_cooccurrence={cooccurring_ids}",
                )
            )

            # 5b. Cross-domain (visual + text) truck frame search
            res_cross = toolkit.search_frames(object_label="truck", limit=100)
            cross_sources = {r["source_type"] for r in res_cross["results"]}
            cross_ok = cross_sources == {"visual", "text"}
            record_frame_case(
                "ret_05b_cross_domain_trucks",
                "cross_domain_object",
                "object_label='truck'",
                exp_cross_domain_truck_obs,
                res_cross,
                extra_check=cross_ok,
                extra_note=f"source_types={sorted(cross_sources)}",
            )

            # 6. Specific time window (API + toolkit)
            res_tw = toolkit.search_frames(run_id="ret_09", start_ts_sec=60.0, end_ts_sec=200.0, limit=50)
            api_tw = client.get(
                "/api/patrols/ret_09/observations",
                params={"start_ts_sec": 60, "end_ts_sec": 200},
            )
            record_frame_case(
                "ret_06_time_window",
                "time_window",
                "run_id='ret_09', 60<=ts<=200",
                exp_tw_ret09,
                res_tw,
                extra_check=(api_tw.status_code == 200 and len(api_tw.json()) == len(exp_tw_ret09)),
            )

            # 7. Vehicle in specific zone
            res_zone_veh = toolkit.search_frames(
                object_label="truck",
                zone_id="zone_entrance",
                run_id="ret_03",
                limit=50,
            )
            record_frame_case(
                "ret_07_vehicle_in_zone",
                "object_and_zone",
                "run_id='ret_03', object_label='truck', zone_id='zone_entrance'",
                exp_truck_entrance_ret03,
                res_zone_veh,
            )

            # 8. Nonexistent object
            res_none = toolkit.search_frames(query="unmatched_helicopter_999", limit=50)
            record_frame_case(
                "ret_08_nonexistent_object",
                "empty_result",
                "query='unmatched_helicopter_999'",
                [],
                res_none,
            )

            # 9. Quotes, hyphens, and punctuation
            res_quoted_f150 = toolkit.search_frames(query='"Ford F-150"', limit=100)
            record_frame_case(
                "ret_09a_quoted_hyphen_f150",
                "quoted_hyphen_phrase",
                'query=\'"Ford F-150"\'',
                exp_ford_f150_obs,
                res_quoted_f150,
            )
            res_punct_f150 = toolkit.search_frames(query="Ford F-150?! (garage)", limit=100)
            exp_punct = [
                o.observation_id
                for o in all_obs
                if o.observation_id in exp_ford_f150_obs and o.zone_id == "zone_garage"
            ]
            record_frame_case(
                "ret_09b_punctuation_hyphen",
                "punctuation_hyphen",
                "query='Ford F-150?! (garage)'",
                exp_punct,
                res_punct_f150,
            )
            res_hoodie = toolkit.search_frames(query='"dark hoodie"', run_id="ret_04", limit=50)
            record_frame_case(
                "ret_09c_quoted_phrase",
                "quoted_phrase",
                'query=\'"dark hoodie"\'',
                exp_dark_hoodie_obs,
                res_hoodie,
            )

            # 10. Empty and malformed inputs (must NEVER throw OperationalError or leak whole DB on punctuation)
            res_blank = toolkit.search_frames(query="   ", run_id="ret_04", limit=50)
            exp_ret04 = [o.observation_id for o in all_obs if o.run_id == "ret_04"]
            record_frame_case(
                "ret_10a_whitespace_query_browse",
                "empty_query_browse",
                "query='   ', run_id='ret_04'",
                exp_ret04,
                res_blank,
            )

            malformed_queries = [
                '"""',
                "AND OR NOT",
                "near(a, b",
                "zone_id:*^(",
                "-- ; DROP TABLE observations;",
                "truck OR ((car",
            ]
            for idx, bad_q in enumerate(malformed_queries):
                err = False
                hits_obs_ids: list[str] = []
                meta_ok = True
                try:
                    hits_tk = toolkit.search_frames(query=bad_q, limit=50)
                    hits_ev = repo.search_events_fts(bad_q)
                    hits_obs_ids = list(hits_tk["observation_ids"])
                    meta_ok = _has_required_frame_fields(hits_tk["results"])
                    total_hits = len(hits_obs_ids) + len(hits_ev)
                except Exception as exc:
                    err = True
                    bad_msg = f"{type(exc).__name__}: {exc}"
                    total_hits = 0
                else:
                    bad_msg = "Handled cleanly"
                tp_m, fp_m, fn_m, prec_m, rec_m, f1_m = _compute_set_metrics([], hits_obs_ids)
                results.append(
                    RetrievalCaseResult(
                        case_id=f"ret_10_{idx}_malformed",
                        query_type="malformed_fts5",
                        query_input=bad_q,
                        expected_evidence_ids=[],
                        returned_evidence_ids=sorted(hits_obs_ids),
                        tp=tp_m,
                        fp=fp_m,
                        fn=fn_m,
                        precision=prec_m,
                        recall=rec_m,
                        f1=f1_m,
                        expected_exact_hits=0,
                        actual_hits=total_hits,
                        metadata_complete=meta_ok,
                        no_error=(not err),
                        passed=(not err and meta_ok and total_hits == 0),
                        details=bad_msg,
                    )
                )

    micro_tp = sum(r.tp for r in results)
    micro_fp = sum(r.fp for r in results)
    micro_fn = sum(r.fn for r in results)
    micro_p = round(micro_tp / (micro_tp + micro_fp), 4) if (micro_tp + micro_fp) > 0 else None
    micro_r = round(micro_tp / (micro_tp + micro_fn), 4) if (micro_tp + micro_fn) > 0 else None
    micro_f1 = (
        round((2.0 * micro_p * micro_r) / (micro_p + micro_r), 4)
        if micro_p is not None and micro_r is not None and (micro_p + micro_r) > 0.0
        else None
    )
    passed_cnt = sum(1 for r in results if r.passed)
    return RetrievalEvaluationReport(
        total_cases=len(results),
        passed_cases=passed_cnt,
        failed_cases=len(results) - passed_cnt,
        micro_tp=micro_tp,
        micro_fp=micro_fp,
        micro_fn=micro_fn,
        micro_precision=micro_p,
        micro_recall=micro_r,
        micro_f1=micro_f1,
        f150_equivalence_verified=f150_eq,
        cross_domain_verified=cross_ok,
        cases=results,
    )


def save_retrieval_results(
    report: RetrievalEvaluationReport,
    output_dir: Path = RESULTS_DIR,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "retrieval_evaluation.json"
    csv_path = output_dir / "retrieval_evaluation.csv"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "case_id",
                "query_type",
                "query_input",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
                "actual_hits",
                "metadata_complete",
                "no_error",
                "passed",
                "details",
            ],
        )
        writer.writeheader()
        for c in report.cases:
            writer.writerow(
                {
                    "case_id": c.case_id,
                    "query_type": c.query_type,
                    "query_input": c.query_input,
                    "tp": c.tp,
                    "fp": c.fp,
                    "fn": c.fn,
                    "precision": c.precision,
                    "recall": c.recall,
                    "f1": c.f1,
                    "actual_hits": c.actual_hits,
                    "metadata_complete": c.metadata_complete,
                    "no_error": c.no_error,
                    "passed": c.passed,
                    "details": c.details,
                }
            )
    return {"json": json_path, "csv": csv_path}


if __name__ == "__main__":
    rep = evaluate_frame_retrieval()
    paths = save_retrieval_results(rep)
    print(
        f"Retrieval evaluation: {rep.passed_cases}/{rep.total_cases} passed, "
        f"{rep.failed_cases} failed | micro_P={rep.micro_precision} micro_R={rep.micro_recall} micro_F1={rep.micro_f1}"
    )
    for c in rep.cases:
        if not c.passed:
            print(f"  [FAIL] {c.case_id}: {c.details}")
    print("Saved:", {k: str(v) for k, v in paths.items()})
