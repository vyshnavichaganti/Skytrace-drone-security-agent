"""Milestone 9 evaluation framework tests: metrics, ground truth, deduplication, analyst scoring, and benchmarks."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.evaluate_analyst import evaluate_analyst_agent, save_analyst_evaluation_results
from benchmarks.evaluate_events import (
    evaluate_ground_truth_dataset,
    compute_prf,
    save_event_evaluation_results,
)
from benchmarks.evaluate_robustness import run_robustness_suite, save_robustness_results
from benchmarks.ground_truth import (
    ExpectedAlertSpec,
    GroundTruthDataset,
    InlineFrameSpec,
    ScenarioGroundTruth,
    build_default_ground_truth_dataset,
    load_ground_truth_dataset,
    save_ground_truth_dataset,
)
from benchmarks.run_benchmarks import (
    BenchmarkSuiteReport,
    compute_latency_stats,
    run_api_responsiveness_benchmark,
    run_query_scaling_benchmark,
    run_single_workload,
    run_sqlite_wal_concurrency_benchmark,
    save_benchmark_results,
)


def test_metric_calculations_and_edge_cases() -> None:
    m1 = compute_prf("RULE_TEST", tp=3, fp=1, fn=0, dup_emissions=0)
    assert m1.precision == pytest.approx(0.75)
    assert m1.recall == pytest.approx(1.0)
    assert m1.f1 == pytest.approx(0.8571, abs=1e-4)

    m_zero = compute_prf("RULE_NONE", tp=0, fp=0, fn=0)
    assert m_zero.precision is None
    assert m_zero.recall is None
    assert m_zero.f1 is None

    m_miss = compute_prf("RULE_MISS", tp=0, fp=2, fn=1)
    assert m_miss.precision == 0.0
    assert m_miss.recall == 0.0
    assert m_miss.f1 is None


def test_ground_truth_dataset_roundtrip_and_categories(tmp_path: Path) -> None:
    out_path = save_ground_truth_dataset(tmp_path / "gt.json")
    loaded = load_ground_truth_dataset(out_path)
    assert len(loaded.scenarios) >= 14
    all_cats = {cat for sc in loaded.scenarios for cat in sc.categories}
    for required in (
        "normal_patrol",
        "restricted_zone_entry",
        "loitering",
        "after_hours_activity",
        "repeat_entry",
        "unknown_object",
        "missing_telemetry",
        "incomplete_frame_data",
        "repeated_observations_without_duplicate_alerts",
        "similar_but_non_identical_vehicles",
    ):
        assert required in all_cats


def test_ground_truth_matching_severity_and_scenario_isolation() -> None:
    # Build two minimal scenarios verifying isolation and severity/false-positive scoring
    ds = GroundTruthDataset(
        dataset_version="test-1.0",
        description="Isolated matching test",
        identity_policy="is_identity_verified=False",
        scenarios=[
            ScenarioGroundTruth(
                eval_id="iso_normal",
                title="Normal check",
                categories=["normal_patrol"],
                inline_frames=[
                    InlineFrameSpec(
                        frame_index=0,
                        timestamp_sec=0.0,
                        zone_id="zone_entrance",
                        description="Daytime: Blue truck passing entrance.",
                    )
                ],
                expected_alerts=[],
            ),
            ScenarioGroundTruth(
                eval_id="iso_restricted_wrong_sev",
                title="Wrong expected severity triggers FN + unmatched FP",
                categories=["restricted_zone_entry"],
                inline_frames=[
                    InlineFrameSpec(
                        frame_index=0,
                        timestamp_sec=0.0,
                        zone_id="zone_restricted_yard",
                        description="Person walking in restricted yard.",
                    ),
                    InlineFrameSpec(
                        frame_index=1,
                        timestamp_sec=5.0,
                        zone_id="zone_restricted_yard",
                        description="Person standing in restricted yard.",
                    ),
                ],
                expected_alerts=[
                    ExpectedAlertSpec(
                        rule_id="RULE_RESTRICTED_ZONE_ENTRY",
                        zone_id="zone_restricted_yard",
                        severity="low",  # System emits high; mismatch -> FN
                        expected_object_class="person",
                    )
                ],
            ),
        ],
    )
    rep = evaluate_ground_truth_dataset(ds)
    assert rep.scenarios[0].tp == 0 and rep.scenarios[0].fp == 0 and rep.scenarios[0].fn == 0
    # Prior scenario's truck must not leak into second scenario; wrong severity causes FN=1
    assert rep.scenarios[1].fn == 1
    assert rep.scenarios[1].tp == 0


def test_duplicate_suppression_scoring_and_uncertainty_preservation() -> None:
    rep = evaluate_ground_truth_dataset(build_default_ground_truth_dataset())
    restricted = next(s for s in rep.scenarios if s.eval_id == "gt_04_restricted_zone_entry")
    assert restricted.tp == 1
    assert restricted.fp == 0
    assert restricted.duplicate_suppression_ok is True

    repeat_case = next(s for s in rep.scenarios if s.eval_id == "gt_05_repeat_entry_cross_patrol")
    assert repeat_case.tp == 1
    assert repeat_case.uncertainty_preserved_ok is True


def test_event_evaluation_reproducibility_and_csv_export(tmp_path: Path) -> None:
    ds = build_default_ground_truth_dataset()
    rep_a = evaluate_ground_truth_dataset(ds)
    rep_b = evaluate_ground_truth_dataset(ds)
    assert rep_a.overall == rep_b.overall
    assert [s.predicted_unique_alert_keys for s in rep_a.scenarios] == [
        s.predicted_unique_alert_keys for s in rep_b.scenarios
    ]
    paths = save_event_evaluation_results(rep_a, output_dir=tmp_path)
    assert paths["json"].exists()
    assert paths["rules_csv"].exists()
    assert paths["scenarios_csv"].exists()


def test_analyst_evaluation_scoring_and_robustness(tmp_path: Path) -> None:
    analyst_rep = evaluate_analyst_agent()
    assert analyst_rep.distinct_questions_count >= 25
    assert analyst_rep.answer_correctness == 1.0
    assert analyst_rep.mean_citation_validity == 1.0
    assert analyst_rep.mean_citation_completeness == 1.0
    assert analyst_rep.unsupported_claim_rate == 0.0
    assert analyst_rep.empty_evidence_accuracy == 1.0
    assert analyst_rep.greeting_and_offtopic_accuracy == 1.0
    assert analyst_rep.recommendation_safety_rate == 1.0
    assert analyst_rep.identity_uncertainty_preservation_rate == 1.0
    assert analyst_rep.multiturn_context_accuracy == 1.0
    assert analyst_rep.readonly_integrity_rate == 1.0
    assert analyst_rep.latency_stats.median_ms > 0.0
    assert analyst_rep.live_gemini_status == "not_executed_missing_credentials"
    out_a = save_analyst_evaluation_results(analyst_rep, output_dir=tmp_path)
    assert out_a["csv"].exists() and out_a["json"].exists()

    rob_rep = run_robustness_suite()
    assert rob_rep.passed_cases == rob_rep.total_cases
    out_r = save_robustness_results(rob_rep, output_dir=tmp_path)
    assert out_r["csv"].exists() and out_r["json"].exists()


def test_benchmark_latency_stats_and_output_schema() -> None:
    stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert stats.samples == 5
    assert stats.median_ms == 30.0
    assert stats.p95_ms == 100.0

    # Small deterministic workload validating end-to-end schema without long wait
    w_res = run_single_workload(
        50,
        query_iterations=5,
        ingestion_budget_sec=30.0,
        correlation_budget_sec=60.0,
    )
    assert w_res.status == "completed"
    assert w_res.frames_ingested == 50
    assert w_res.setup_generation_sec >= 0.0
    assert w_res.total_processing_time_sec > 0.0
    assert w_res.fts5_search_latency is not None
    assert w_res.structured_query_latency is not None
    assert w_res.analyst_retrieval_latency is not None

    q_rows = run_query_scaling_benchmark((100,), query_iterations=5)
    suite = BenchmarkSuiteReport(
        generated_at="2026-12-01T00:00:00Z",
        environment={"python_version": "3.10.9"},
        database_settings={"journal_mode": "wal"},
        query_iterations=5,
        workloads=[w_res],
        query_scaling=q_rows,
    )
    assert suite.workloads[0].workload_frames == 50
    assert suite.query_scaling[0].scale_frames == 100


def test_extended_ground_truth_latency_robustness_and_ablation(tmp_path: Path) -> None:
    from benchmarks.evaluate_ablation import run_ablation_suite, save_ablation_results

    ds = build_default_ground_truth_dataset()
    assert len(ds.scenarios) >= 19
    eval_ids = {s.eval_id for s in ds.scenarios}
    for req_id in (
        "gt_16_night_loitering",
        "gt_17_midnight_wrap_after_hours",
        "gt_18_authorized_delivery",
        "gt_19_stale_telemetry_gap",
    ):
        assert req_id in eval_ids

    ev_rep = evaluate_ground_truth_dataset(ds)
    assert ev_rep.overall.precision == 1.0
    assert ev_rep.overall.recall == 1.0
    assert ev_rep.overall.f1 == 1.0
    assert ev_rep.mean_processing_latency_ms > 0.0
    assert ev_rep.mean_trigger_delay_sec is not None

    rob_rep = run_robustness_suite()
    assert rob_rep.total_cases >= 20
    assert rob_rep.failed_cases == 0

    abl_rep = run_ablation_suite(ds)
    by_id = {c.condition_id: c for c in abl_rep.conditions}
    assert by_id["full_system"].f1 == 1.0
    assert (by_id["no_entity_correlation"].recall or 0.0) < 1.0
    assert by_id["no_replay_deduplication"].raw_alerts_emitted > by_id["full_system"].raw_alerts_emitted
    assert by_id["no_zone_eligibility_policy"].fp > by_id["full_system"].fp

    abl_paths = save_ablation_results(abl_rep, output_dir=tmp_path)
    assert abl_paths["json"].exists() and abl_paths["csv"].exists()


def test_sqlite_wal_concurrency_api_load_and_bounded_prompt(tmp_path: Path) -> None:
    from benchmarks.run_scalability_100k_and_context import measure_raw_vs_hierarchical_context

    wal_res = run_sqlite_wal_concurrency_benchmark(
        scale_frames=100,
        duration_sec=0.5,
        reader_threads=2,
    )
    assert wal_res.journal_mode.lower() == "wal"
    assert wal_res.foreign_keys == 1
    assert wal_res.busy_timeout_ms == 5000
    assert wal_res.lock_errors_count == 0
    assert wal_res.unexpected_errors == []
    assert wal_res.writer_ops_completed > 0
    assert wal_res.reader_ops_completed > 0
    assert wal_res.checkpoint_latency_ms >= 0.0

    ep_rows, api_conc = run_api_responsiveness_benchmark(
        scale_frames=100,
        iterations=2,
        concurrent_workers=2,
    )
    assert len(ep_rows) == 9
    assert all(r.error_count == 0 and r.status_200_count == r.iterations for r in ep_rows)
    assert api_conc.error_count == 0
    assert api_conc.status_200_count == api_conc.total_requests

    w_res = run_single_workload(50, query_iterations=3, ingestion_budget_sec=30.0, correlation_budget_sec=60.0)
    q_rows = run_query_scaling_benchmark((100,), query_iterations=3)
    assert q_rows[0].event_query_latency is not None
    suite = BenchmarkSuiteReport(
        generated_at="2026-12-02T00:00:00Z",
        environment={"python_version": "3.10.9"},
        database_settings={"journal_mode": "wal", "busy_timeout_ms": 5000},
        query_iterations=3,
        workloads=[w_res],
        query_scaling=q_rows,
        wal_concurrency=wal_res,
        api_endpoints=ep_rows,
        api_concurrency=api_conc,
    )
    saved = save_benchmark_results(suite, output_dir=tmp_path)
    assert saved["csv"].exists()
    assert saved["query_scaling_csv"].exists()
    assert saved["wal_concurrency_csv"].exists()
    assert saved["api_latency_csv"].exists()

    ctx_rows = measure_raw_vs_hierarchical_context((50, 250))
    assert len(ctx_rows) == 2
    assert ctx_rows[1].bounded_analyst_prompt_chars < ctx_rows[1].raw_observations_chars
    assert ctx_rows[1].bounded_compression_ratio_x > 1.0
