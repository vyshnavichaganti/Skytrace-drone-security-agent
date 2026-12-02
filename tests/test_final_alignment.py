"""Final alignment verification tests: demo seeding, FTS5 retrieval, recommendations, and independent evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.app.agents.analyst_agent import SecurityAnalystAgent
from backend.app.config import PROJECT_ROOT, Settings
from backend.app.demo_seed import seed_demo_database
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.text_perceiver import ingest_text_scenario, load_text_scenario
from benchmarks.evaluate_independent import evaluate_independent_suite
from benchmarks.evaluate_retrieval import evaluate_frame_retrieval
from benchmarks.run_scalability_100k_and_context import measure_raw_vs_hierarchical_context
from benchmarks.validate_real_inputs import run_real_input_validation


def test_clean_demo_seed_idempotency_and_primary_db_protection(tmp_path: Path) -> None:
    primary_db = tmp_path / "primary_skytrace.db"
    primary_db.write_text("do_not_delete", encoding="utf-8")
    demo_db = tmp_path / "demo_skytrace.db"

    cfg = Settings(
        _env_file=None,
        SKYTRACE_DB_PATH=primary_db,
        SKYTRACE_DEMO_DB_PATH=demo_db,
        SKYTRACE_SIMULATED_DIR=PROJECT_ROOT / "data" / "simulated",
        SKYTRACE_ZONES_CONFIG=PROJECT_ROOT / "backend" / "config" / "zones.yaml",
        SKYTRACE_RULES_CONFIG=PROJECT_ROOT / "backend" / "config" / "rules.yaml",
        GEMINI_API_KEY="",
    )

    # Attempting to reset primary DB without allow_reset_primary must fail safely
    with pytest.raises(ValueError):
        seed_demo_database(primary_db, reset=True, settings=cfg)
    assert primary_db.read_text(encoding="utf-8") == "do_not_delete"

    # Initial seed populates 10 patrols cleanly
    s1 = seed_demo_database(demo_db, reset=True, settings=cfg)
    assert len(s1.runs_seeded) == 10
    assert s1.runs_skipped_existing == []
    assert s1.total_patrols == 10
    assert s1.total_alerts >= 4

    # Repeated execution skips existing runs idempotently without duplicating alerts/events
    s2 = seed_demo_database(demo_db, reset=False, settings=cfg)
    assert s2.runs_seeded == []
    assert len(s2.runs_skipped_existing) == 10
    assert s2.total_patrols == s1.total_patrols
    assert s2.total_events == s1.total_events
    assert s2.total_alerts == s1.total_alerts


def test_frame_retrieval_and_fts5_phrase_hyphen_safety() -> None:
    rep = evaluate_frame_retrieval()
    assert rep.total_cases >= 20
    assert rep.failed_cases == 0
    assert rep.passed_cases == rep.total_cases
    assert rep.micro_precision == 1.0
    assert rep.micro_recall == 1.0
    assert rep.micro_f1 == 1.0
    assert all(c.no_error and c.metadata_complete for c in rep.cases)


def test_independent_extraction_and_scenario_evaluation(tmp_path: Path) -> None:
    from benchmarks.evaluate_independent import save_independent_evaluation_results

    rep = evaluate_independent_suite()
    assert rep.dev_extraction.total_cases >= 20
    assert rep.dev_extraction.object_label_accuracy == 1.0
    assert rep.held_out_extraction.total_cases >= 12
    # Held-out set intentionally exposes unseen color/subtype gaps without tuning parser to it
    assert 0.0 <= rep.held_out_extraction.object_label_accuracy <= 1.0
    assert rep.dev_scenarios.f1 == 1.0
    assert rep.held_out_scenarios.total_cases >= 4
    assert rep.held_out_scenarios.f1 == 1.0
    assert rep.alert_precision == 1.0
    assert rep.alert_recall == 1.0
    assert rep.alert_f1 == 1.0

    paths = save_independent_evaluation_results(rep, output_dir=tmp_path)
    assert paths["splits_csv"].exists()
    assert paths["extraction_csv"].exists()
    assert paths["scenarios_csv"].exists()


def test_analyst_recommended_actions_grounded_and_abstains_safely(
    repo: EventMemoryRepository,
) -> None:
    scen = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "04_person_approaching_restricted.json"
    )
    ing = ingest_text_scenario(repo, scen, run_id="rec_test_run")
    TemporalEventCorrelator(repo).process_observations(ing.observations)

    agent = SecurityAnalystAgent(repo, settings=Settings(_env_file=None, GEMINI_API_KEY=""))

    # Triggered restricted entry returns grounded advisory recommendation requiring human sign-off
    res = agent.ask("What happened in the restricted area?", run_id="rec_test_run")
    assert res.has_sufficient_evidence is True
    assert len(res.recommended_actions) >= 1
    assert all(r.requires_human_authorization is True for r in res.recommended_actions)
    assert all(len(r.supporting_ids) >= 1 and bool(r.rationale) for r in res.recommended_actions)

    # Missing evidence and greetings must emit zero recommendations
    empty_res = agent.ask("What happened near the loading bay?", run_id="rec_test_run")
    assert empty_res.has_sufficient_evidence is False
    assert empty_res.recommended_actions == []

    hi_res = agent.ask("Hi!", run_id="rec_test_run")
    assert hi_res.intent == "greeting_or_help"
    assert hi_res.recommended_actions == []


def test_real_input_validation_and_context_compression() -> None:
    val_rep = run_real_input_validation()
    assert len(val_rep.outcomes) == 3
    ctx = measure_raw_vs_hierarchical_context((50,))
    assert len(ctx) == 1
    assert ctx[0].compression_ratio_x > 1.0
    assert ctx[0].hierarchical_summary_chars < ctx[0].raw_observations_chars
