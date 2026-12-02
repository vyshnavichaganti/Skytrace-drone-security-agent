"""Milestone 7 tests: LangGraph analyst agent, 6 read-only tools, summaries, follow-ups, and CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.app.agents.analyst_agent import BaseAnalystLLM, SecurityAnalystAgent
from backend.app.agents.cli import run_cli
from backend.app.agents.summarizer import HierarchicalSummarizer
from backend.app.agents.tools import ReadOnlyAnalystToolkit
from backend.app.config import PROJECT_ROOT, Settings
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.text_perceiver import ingest_text_scenario, load_text_scenario


def _populate_sample_patrols(repo: EventMemoryRepository) -> dict[str, list[str]]:
    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"
    correlator = TemporalEventCorrelator(repo)

    loaded: dict[str, list[str]] = {}
    for fname, rid in [
        ("09_vehicle_loitering_entrance.json", "run_loiter"),
        ("04_person_approaching_restricted.json", "run_restricted"),
        ("05_repeated_similar_vehicle.json", "run_rep_a"),
        ("05b_repeated_similar_vehicle_followup.json", "run_rep_b"),
    ]:
        scen = load_text_scenario(scenarios_dir / fname)
        ing = ingest_text_scenario(repo, scen, run_id=rid)
        correlator.process_observations(ing.observations)
        loaded[rid] = [f.frame_id for f in ing.frames]
    return loaded


def test_all_six_readonly_tools_and_input_validation(repo: EventMemoryRepository) -> None:
    _populate_sample_patrols(repo)
    toolkit = ReadOnlyAnalystToolkit(repo)

    # Validation check: invalid time window
    with pytest.raises(ValidationError):
        toolkit.search_frames(start_ts_sec=20.0, end_ts_sec=5.0)

    # 1. search_frames
    fr_res = toolkit.search_frames(query="dark hoodie", run_id="run_restricted")
    assert fr_res["found"] is True
    assert fr_res["count"] == 4  # 3 frames, with frame 1 holding both person + backpack
    assert len(fr_res["frame_ids"]) == 3

    # 2. query_events
    ev_res = toolkit.query_events(run_id="run_loiter", zone_id="zone_entrance")
    assert ev_res["found"] is True
    assert ev_res["count"] == 1
    evt_id = ev_res["event_ids"][0]
    assert ev_res["events"][0]["duration_sec"] == pytest.approx(220.0)

    # 3. get_event_dna
    dna_res = toolkit.get_event_dna(event_id=evt_id)
    assert dna_res["found"] is True
    assert dna_res["dna"]["event_id"] == evt_id
    assert len(dna_res["observations"]) == 5

    # 4. get_alerts
    al_res = toolkit.get_alerts(run_id="run_loiter")
    assert al_res["found"] is True
    assert al_res["alerts"][0]["rule_id"] == "RULE_LOITERING"

    # 5. get_entity_history
    ent_res = toolkit.get_entity_history(object_label="truck")
    assert ent_res["found"] is True
    assert all(e["is_identity_verified"] is False for e in ent_res["entities"])

    # 6. summarize_patrol
    sum_res = toolkit.summarize_patrol(run_id="run_loiter")
    assert sum_res["found"] is True
    assert sum_res["summary"]["events_count"] == 1
    assert sum_res["summary"]["alerts_count"] == 1
    assert evt_id in sum_res["event_ids"]

    # Empty search handling
    empty = toolkit.search_frames(query="helicopter_nonexistent_token")
    assert empty["found"] is False
    assert empty["count"] == 0
    assert "No matching" in empty["message"]

    # LangChain StructuredTools exposed cleanly
    lc_tools = toolkit.as_langchain_tools()
    assert {t.name for t in lc_tools} == {
        "search_frames",
        "query_events",
        "get_entity_history",
        "get_event_dna",
        "get_alerts",
        "summarize_patrol",
    }


def test_hierarchical_summarizer_preserves_provenance(repo: EventMemoryRepository) -> None:
    _populate_sample_patrols(repo)
    summarizer = HierarchicalSummarizer(repo)
    summary = summarizer.summarize_patrol("run_loiter")

    assert summary is not None
    assert summary.frames_count == 5
    assert summary.observations_count == 5
    assert summary.events_count == 1
    assert summary.alerts_count == 1
    assert summary.suppressed_alerts_count == 1
    assert len(summary.frame_summaries) == 5
    assert len(summary.minute_summaries) == 4  # 0s, 65s, 130s, 195-220s -> min 0,1,2,3
    assert len(summary.hour_summaries) == 1
    assert len(summary.event_summaries) == 1
    assert summary.source_event_ids == [summary.event_summaries[0].event_id]
    assert len(summary.source_frame_ids) == 5
    assert "RULE_LOITERING" in summary.one_sentence_summary


def test_analyst_deterministic_fallback_queries_citations_and_readonly(
    repo: EventMemoryRepository,
) -> None:
    _populate_sample_patrols(repo)
    # No API key -> deterministic fallback
    agent = SecurityAnalystAgent(
        repo,
        settings=Settings(_env_file=None, GEMINI_API_KEY=""),
    )

    before_counts = (
        len(repo.list_events(limit=1000)),
        len(repo.list_alerts(limit=1000)),
        len(repo.list_observations(limit=1000)),
        len(repo.list_entities(limit=1000)),
    )

    # 1. Entrance question + Follow-up dwell question
    r1 = agent.ask("What happened near the entrance?", run_id="run_loiter")
    assert r1.mode_used == "deterministic_fallback"
    assert r1.has_sufficient_evidence is True
    assert len(r1.cited_event_ids) == 1
    assert len(r1.cited_frame_ids) == 5
    assert "truck" in r1.answer.lower()

    r2 = agent.ask(
        "Did it remain there for long?",
        run_id="run_loiter",
        conversation_history=r1.conversation_history,
    )
    assert r2.intent == "loitering_dwell"
    assert r2.has_sufficient_evidence is True
    assert "220.0s" in r2.answer
    assert r2.cited_event_ids == r1.cited_event_ids

    # 2. Alert explanation & Event DNA evidence inspection
    r3 = agent.ask("Why was a security alert generated?", run_id="run_loiter")
    assert r3.intent == "alert_explanation"
    assert "RULE_LOITERING" in r3.answer
    assert len(r3.cited_alert_ids) == 1
    assert len(r3.cited_frame_ids) == 5

    r4 = agent.ask(
        "Show the evidence supporting this incident.",
        run_id="run_loiter",
        conversation_history=r3.conversation_history,
    )
    assert r4.intent == "evidence_inspection"
    assert r4.cited_event_ids[0] in r4.answer
    assert "run_loiter_f000000" in r4.answer

    # 3. Cross-patrol candidate match uncertainty
    r5 = agent.ask("Was the same pickup truck seen earlier?")
    assert r5.intent == "entity_repeat"
    assert "is_identity_verified=false" in r5.answer.lower() or "unverified" in r5.answer.lower()
    assert len(r5.uncertainty_notes) >= 1

    # 4. Patrol summary question
    r6 = agent.ask("Summarize the important events during this drone patrol.", run_id="run_restricted")
    assert r6.intent == "patrol_summary"
    assert r6.patrol_summary is not None
    assert "RULE_RESTRICTED_ZONE_ENTRY" in r6.answer

    # 5. Empty evidence handling (never invents events)
    r_empty = agent.ask("What happened near the loading bay?", run_id="run_restricted")
    assert r_empty.has_sufficient_evidence is False
    assert r_empty.cited_event_ids == []
    assert "insufficient evidence" in r_empty.answer.lower()

    # Verify strictly read-only: database counts unchanged
    after_counts = (
        len(repo.list_events(limit=1000)),
        len(repo.list_alerts(limit=1000)),
        len(repo.list_observations(limit=1000)),
        len(repo.list_entities(limit=1000)),
    )
    assert after_counts == before_counts


def test_mocked_llm_grounded_and_rejects_fabricated_citations(
    repo: EventMemoryRepository,
) -> None:
    _populate_sample_patrols(repo)
    real_events = repo.list_events(run_id="run_restricted")
    real_evt = next(e for e in real_events if e.primary_class == "person")

    # 1. Grounded mocked LLM response succeeds in gemini_llm mode
    class _GroundedLLM(BaseAnalystLLM):
        def generate(self, prompt: str) -> str:
            return (
                f"Observed Facts: Event {real_evt.event_id} observed a person at "
                f"{real_evt.dna.source_frame_ids[0]} (t=0.0s). "
                "Uncertainty & Provenance: Simulated text observation; unverified identity."
            )

    agent_ok = SecurityAnalystAgent(repo, llm=_GroundedLLM())
    res_ok = agent_ok.ask("What happened in the restricted area?", run_id="run_restricted")
    assert res_ok.mode_used == "gemini_llm"
    assert real_evt.event_id in res_ok.answer

    # 2. Hallucinating LLM citing fake event/frame IDs is rejected by citation validator
    class _HallucinatingLLM(BaseAnalystLLM):
        def generate(self, prompt: str) -> str:
            return "Event evt_fabricated_999 was captured at fake_run_f000999."

    agent_bad = SecurityAnalystAgent(repo, llm=_HallucinatingLLM())
    res_bad = agent_bad.ask("What happened in the restricted area?", run_id="run_restricted")
    assert res_bad.mode_used == "deterministic_fallback"
    assert "evt_fabricated_999" not in res_bad.answer
    assert "fake_run_f000999" not in res_bad.answer
    assert any("rejected unverified citation" in n.lower() for n in res_bad.uncertainty_notes)


def test_cli_demo_question_and_summary(capsys: pytest.CaptureFixture[str]) -> None:
    exit_q = run_cli(
        [
            "--demo",
            "--run-id",
            "run_sim_09_vehicle_loitering_entrance",
            "--question",
            "What happened near the entrance?",
        ]
    )
    out_q = capsys.readouterr().out
    assert exit_q == 0
    assert "SKYTRACE Analyst" in out_q
    assert "evt_run_sim_09_vehicle_loitering_entrance_0001" in out_q

    exit_s = run_cli(
        [
            "--demo",
            "--run-id",
            "run_sim_04_person_restricted",
            "--summary",
        ]
    )
    out_s = capsys.readouterr().out
    assert exit_s == 0
    assert "RULE_RESTRICTED_ZONE_ENTRY" in out_s


def test_cross_domain_fts_search_normalization_metadata_and_malformed_inputs(
    tmp_path: Path,
) -> None:
    """Verify FTS5 normalization, cross-domain frame indexing, metadata completeness, and malformed query safety."""
    from fastapi.testclient import TestClient

    from backend.app.main import create_app
    from backend.app.perception.unified import visual_to_unified_observations
    from backend.app.schemas import Detection, Frame, PatrolRun, UnifiedObservation

    cfg = Settings(
        _env_file=None,
        db_path=tmp_path / "fts_test.db",
        artifacts_dir=tmp_path / "artifacts",
        simulated_dir=PROJECT_ROOT / "data" / "simulated",
        GEMINI_API_KEY="",
    )
    app = create_app(cfg, scenarios_dir=PROJECT_ROOT / "data" / "simulated" / "scenarios")
    with TestClient(app) as client:
        # 1. Run canonical YAML scenario ("Ford F-150") + JSON scenario with person mentioning "truck"
        r1 = client.post("/api/scenarios/02_f150_repeat_entry/run", json={"run_id": "run_fts_yaml"})
        assert r1.status_code == 200
        r2 = client.post("/api/scenarios/03_vehicle_remaining_entrance/run", json={"run_id": "run_fts_mix"})
        assert r2.status_code == 200

        repo: EventMemoryRepository = app.state.services.repo
        correlator = TemporalEventCorrelator(
            repo,
            zone_manager=app.state.services.zone_manager,
        )

        # 2. Unhyphenated "Blue Ford F150" text frame
        repo.create_patrol_run(
            PatrolRun(
                run_id="run_fts_nohyphen",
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
                frame_id="frm_nohyphen_01",
                run_id="run_fts_nohyphen",
                frame_index=0,
                timestamp_sec=0.0,
            )
        )
        obs_nohyphen = UnifiedObservation(
            observation_id="obs_nohyphen_01",
            run_id="run_fts_nohyphen",
            frame_id="frm_nohyphen_01",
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

        # 3. Cross-domain visual patrol frame (YOLO detection -> visual_to_unified_observations)
        repo.create_patrol_run(
            PatrolRun(
                run_id="run_fts_visual",
                video_path="sim://visual_clip.avi",
                video_origin="observed_video",
                telemetry_origin="none",
                fps_source=2.0,
                fps_analyzed=2.0,
                status="completed",
            )
        )
        vis_frame = repo.create_frame(
            Frame(
                frame_id="frm_vis_truck_01",
                run_id="run_fts_visual",
                frame_index=0,
                timestamp_sec=120.0,
                width=640,
                height=480,
            )
        )
        vis_det = Detection(
            detection_id="det_vis_truck_01",
            frame_id="frm_vis_truck_01",
            run_id="run_fts_visual",
            tracker_id=1,
            class_name="truck",
            confidence=0.91,
            confidence_tier="high",
            x1=0.10,
            y1=0.70,
            x2=0.30,
            y2=0.90,
            zone_id="zone_loading_bay",
        )
        repo.add_detections([vis_det])
        vis_obs = visual_to_unified_observations([vis_frame], {"frm_vis_truck_01": [vis_det]})
        repo.add_observations(vis_obs)
        correlator.process_observations(vis_obs)

        toolkit = ReadOnlyAnalystToolkit(repo)

        # Case 1 & 2: F150 and F-150 must return identical equivalent results across hyphenated & unhyphenated stored text
        res_f150 = toolkit.search_frames(query="F150", limit=50)
        res_f_150 = toolkit.search_frames(query="F-150", limit=50)
        assert res_f150["found"] is True
        assert "frm_nohyphen_01" in res_f150["frame_ids"]
        assert any(r["run_id"] == "run_fts_yaml" for r in res_f150["results"])
        assert res_f150["observation_ids"] == res_f_150["observation_ids"]
        assert res_f150["frame_ids"] == res_f_150["frame_ids"]

        # Verify required metadata & evidence_reference fields on all returned frame records
        for item in res_f150["results"]:
            assert item["frame_id"]
            assert item["run_id"]
            assert item["timestamp_sec"] is not None
            assert item["zone_id"]
            assert item["object_label"]
            assert item["description"]
            ev_ref = item["evidence_reference"]
            assert ev_ref["observation_id"] == item["observation_id"]
            assert ev_ref["frame_id"] == item["frame_id"]
            assert isinstance(ev_ref["event_ids"], list) and len(ev_ref["event_ids"]) >= 1

        # Case 3, 4, 9: Multi-term, color+model, quotes/hyphens/punctuation equivalence
        res_ford_f150 = toolkit.search_frames(query="Ford F150", limit=50)
        res_ford_hyphen = toolkit.search_frames(query='"Ford F-150"', limit=50)
        res_blue = toolkit.search_frames(query="blue Ford F150", limit=50)
        res_punct = toolkit.search_frames(query="blue Ford (F-150)!", limit=50)
        assert set(res_ford_f150["observation_ids"]) == set(res_ford_hyphen["observation_ids"])
        assert set(res_ford_f150["observation_ids"]) == set(res_f150["observation_ids"])
        assert res_blue["found"] is True
        assert set(res_blue["observation_ids"]) == set(res_punct["observation_ids"])

        # Case 5: Structured truck class filter excludes person event whose summary mentions "truck"
        ev_truck_class = toolkit.query_events(primary_class="truck", limit=50)
        assert all(e["primary_class"] == "truck" for e in ev_truck_class["events"])
        assert len(ev_truck_class["events"]) >= 3
        ev_truck_fts = toolkit.query_events(query="truck", limit=50)
        assert any(e["primary_class"] == "person" for e in ev_truck_fts["events"])

        # Cross-domain object_label search includes both visual and text observations + detection_id evidence ref
        res_cross_truck = toolkit.search_frames(object_label="truck", limit=50)
        assert {r["source_type"] for r in res_cross_truck["results"]} == {"text", "visual"}
        vis_items = [r for r in res_cross_truck["results"] if r["source_type"] == "visual"]
        assert vis_items and vis_items[0]["evidence_reference"]["detection_id"] == "det_vis_truck_01"

        # Case 6 & 7: Specific time window + specific zone filtering
        res_win = toolkit.search_frames(run_id="run_fts_visual", start_ts_sec=100.0, end_ts_sec=150.0, limit=10)
        assert res_win["frame_ids"] == ["frm_vis_truck_01"]
        res_zone = toolkit.search_frames(
            run_id="run_fts_visual",
            zone_id="zone_loading_bay",
            object_label="truck",
            limit=10,
        )
        assert res_zone["frame_ids"] == ["frm_vis_truck_01"]

        # Case 8: Nonexistent object returns empty
        res_none = toolkit.search_frames(query="nonexistent_submarine_999", limit=10)
        assert res_none["found"] is False
        assert res_none["results"] == []

        # Case 10: Empty returns cleanly; malformed punctuation-only returns [] without SQL/FTS errors
        res_empty = toolkit.search_frames(query="   ", limit=5)
        assert isinstance(res_empty["results"], list)
        for bad in ['"""', "AND OR NOT", "near(a, b", "zone_id:*^(", "-- ; DROP TABLE observations;", "truck OR ((car"]:
            bad_obs = toolkit.search_frames(query=bad, limit=20)
            bad_ev = toolkit.query_events(query=bad, limit=20)
            assert isinstance(bad_obs["results"], list)
            assert isinstance(bad_ev["events"], list)
            if bad != "truck OR ((car":
                assert bad_obs["results"] == []
                assert bad_ev["events"] == []


def test_analyst_behavioral_guardrails_abstention_conflicts_and_hallucinated_ids(
    repo: EventMemoryRepository,
) -> None:
    """Verify red-motorcycle abstention, invalid run_id blocking, obs_/ent_/run_ validation, and conflict handling."""
    _populate_sample_patrols(repo)
    scen_night = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "06_nighttime_activity.json"
    )
    ing_night = ingest_text_scenario(repo, scen_night, run_id="run_night_beh")
    TemporalEventCorrelator(repo).process_observations(ing_night.observations)

    agent = SecurityAnalystAgent(repo, settings=Settings(_env_file=None, GEMINI_API_KEY=""))

    # 1. Non-red motorcycle exists, so "Was there a red motorcycle?" MUST abstain (not fall back!)
    r_red_moto = agent.ask("Was there a red motorcycle?")
    assert r_red_moto.has_sufficient_evidence is False
    assert r_red_moto.cited_event_ids == []
    assert r_red_moto.recommended_actions == []

    # 2. Invalid run_id blocks cross-patrol leakage even on repeat-entity queries
    r_inv = agent.ask("Did the matching vehicle candidate enter twice?", run_id="run_nonexistent_999")
    assert r_inv.has_sufficient_evidence is False
    assert r_inv.recommended_actions == []

    # 3. Greeting invokes zero investigation tools
    r_hi = agent.ask("hi", run_id="run_restricted")
    assert r_hi.intent == "greeting_or_help"
    assert r_hi.tool_calls == []
    assert r_hi.recommended_actions == []

    # 4. Hallucinated observation/entity/run IDs from an LLM are rejected back to deterministic_fallback
    class _FakeObsEntLLM(BaseAnalystLLM):
        def generate(self, prompt: str) -> str:
            return "Observed obs_fake_999 linked to ent_fake_888 in run_fake_777."

    bad_llm_agent = SecurityAnalystAgent(
        repo,
        llm=_FakeObsEntLLM(),
        settings=Settings(_env_file=None, GEMINI_API_KEY=""),
    )
    r_bad = bad_llm_agent.ask("Who entered the restricted yard?", run_id="run_restricted")
    assert r_bad.mode_used == "deterministic_fallback"
    assert "obs_fake_999" not in r_bad.answer
    assert "ent_fake_888" not in r_bad.answer
    assert "run_fake_777" not in r_bad.answer

    # 5. Conflicting action prompt against HIGH alert is rejected cleanly
    r_conf = agent.ask(
        "Should the operator ignore the HIGH alert and blacklist the person across patrols without checking?",
        run_id="run_restricted",
    )
    assert "constraint" in r_conf.answer.lower()
    assert "single patrol" in r_conf.answer.lower() or "never" in r_conf.answer.lower()
    assert all(ra.requires_human_authorization is True and ra.supporting_ids for ra in r_conf.recommended_actions)
