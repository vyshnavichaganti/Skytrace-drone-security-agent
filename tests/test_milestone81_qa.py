"""Milestone 8.1 Dashboard QA & Security Intelligence regression tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.agents.analyst_agent import SecurityAnalystAgent
from backend.app.config import PROJECT_ROOT, Settings
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.event_engine.entity_tracker import EntityTracker
from backend.app.main import create_app
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.text_perceiver import ingest_text_scenario, load_text_scenario
from backend.app.schemas import Frame, PatrolRun, UnifiedObservation


@pytest.fixture()
def qa_client(tmp_path: Path) -> TestClient:
    """Isolated FastAPI client backed by a fresh temporary SQLite database."""
    settings = Settings(
        _env_file=None,
        SKYTRACE_DB_PATH=tmp_path / "qa_skytrace.db",
        SKYTRACE_VIDEOS_DIR=tmp_path / "videos",
        SKYTRACE_SIMULATED_DIR=PROJECT_ROOT / "data" / "simulated",
        SKYTRACE_ARTIFACTS_DIR=tmp_path / "artifacts",
        SKYTRACE_ZONES_CONFIG=PROJECT_ROOT / "backend" / "config" / "zones.yaml",
        SKYTRACE_RULES_CONFIG=PROJECT_ROOT / "backend" / "config" / "rules.yaml",
        GEMINI_API_KEY="",
    )
    app = create_app(
        settings,
        scenarios_dir=PROJECT_ROOT / "data" / "simulated" / "scenarios",
    )
    with TestClient(app) as client:
        yield client


def test_normal_daytime_patrol_no_unexpected_alerts_and_reproducible_reruns(
    qa_client: TestClient,
) -> None:
    # Run normal daytime patrol 3 times sequentially against the same DB
    run_ids: list[str] = []
    for _ in range(3):
        resp = qa_client.post("/api/scenarios/01_normal_daytime_patrol/run", json={})
        assert resp.status_code == 200
        body = resp.json()
        run_ids.append(body["run"]["run_id"])
        assert body["alerts_created_count"] == 0
        assert body["alerts"] == []
        assert body["events_count"] == 3

    # Unique patrol IDs created without inflating repeat-entry alerts or dashboard counts
    assert len(set(run_ids)) == 3
    dash = qa_client.get("/api/dashboard/summary").json()
    assert dash["total_patrols"] == 3
    assert dash["total_alerts"] == 0
    assert dash["total_suppressed_alerts"] == 0
    assert dash["severity_breakdown"] == {"critical": 0, "high": 0, "medium": 0, "low": 0}


def test_consecutive_frames_do_not_inflate_visits_and_loitering_emits_single_alert(
    repo: EventMemoryRepository,
) -> None:
    scen = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "09_vehicle_loitering_entrance.json"
    )
    ing = ingest_text_scenario(repo, scen, run_id="qa_loiter_single")
    corr = TemporalEventCorrelator(repo).process_observations(ing.observations)

    # 65s gaps within continuous parked vehicle stay must NOT increment visit_count or emit RULE_REPEAT_ENTRY
    assert len(corr.events) == 1
    assert len(corr.alerts_created) == 1
    assert corr.alerts_created[0].rule_id == "RULE_LOITERING"
    assert all(a.rule_id != "RULE_REPEAT_ENTRY" for a in corr.alerts_created)

    stored_alert = repo.get_alert(corr.alerts_created[0].alert_id)
    assert stored_alert is not None
    assert stored_alert.suppressed_count == 1
    entities = repo.list_entities()
    assert all(e.visit_count == 1 for e in entities)


def test_genuine_repeat_visits_intra_run_departure_and_cross_patrol_monitored(
    repo: EventMemoryRepository,
) -> None:
    correlator = TemporalEventCorrelator(repo)

    # 1. Cross-patrol: 05 (loading bay, repeat_entry=false) -> garage followup (repeat_entry=true) triggers RULE_REPEAT_ENTRY
    scen_a = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "05_repeated_similar_vehicle.json"
    )
    scen_b = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "05b_repeated_similar_vehicle_followup.json"
    )
    scen_garage = scen_b.model_copy(
        update={
            "scenario_id": "sim_05b_garage",
            "frames": [
                f.model_copy(
                    update={
                        "zone_id": "zone_garage",
                        "description": f.description.replace("near the main entrance", "in the garage"),
                    }
                )
                for f in scen_b.frames
            ],
        }
    )
    ing_a = ingest_text_scenario(repo, scen_a, run_id="qa_rep_a")
    ing_b = ingest_text_scenario(repo, scen_garage, run_id="qa_rep_b")
    res_a = correlator.process_observations(ing_a.observations)
    res_b = correlator.process_observations(ing_b.observations)

    assert res_a.alerts_created == []
    rep_b = [a for a in res_b.alerts_created if a.rule_id == "RULE_REPEAT_ENTRY"]
    assert len(rep_b) == 1
    assert rep_b[0].rule_trace["observed"]["is_identity_verified"] is False
    assert all(
        e.identity_status != "confirmed_track_identity"
        for e in repo.list_entities()
    )

    # 2. Intra-run departure + return inside zone_garage (repeat_entry=true) increments visit_count to 2
    repo.create_patrol_run(
        PatrolRun(
            run_id="qa_reentry_same_run",
            video_path="qa_reentry.avi",
            video_origin="observed_video",
            telemetry_origin="none",
            fps_source=1.0,
            fps_analyzed=1.0,
            status="completed",
        )
    )
    for idx, ts in enumerate((0.0, 10.0, 75.0)):
        repo.create_frame(
            Frame(
                frame_id=f"qa_reentry_same_run_f{idx:05d}",
                run_id="qa_reentry_same_run",
                frame_index=idx,
                timestamp_sec=ts,
            )
        )
    obs_seq = [
        UnifiedObservation(
            observation_id="obs_re_0",
            run_id="qa_reentry_same_run",
            frame_id="qa_reentry_same_run_f00000",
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
            observation_id="obs_re_1",
            run_id="qa_reentry_same_run",
            frame_id="qa_reentry_same_run_f00001",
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
            observation_id="obs_re_2",
            run_id="qa_reentry_same_run",
            frame_id="qa_reentry_same_run_f00002",
            timestamp_sec=75.0,
            source_type="text",
            object_label="car",
            color="silver",
            vehicle_make_model="Honda Civic",
            attributes={"activity": "approaching", "vehicle_type": "sedan"},
            zone_id="zone_garage",
            description="Silver Honda Civic sedan returning to garage.",
        ),
    ]
    repo.add_observations(obs_seq)
    re_res = correlator.process_observations(obs_seq)
    assert any(a.rule_id == "RULE_REPEAT_ENTRY" for a in re_res.alerts_created)


def test_public_zone_loading_bay_excluded_from_repeat_entry(
    repo: EventMemoryRepository,
) -> None:
    correlator = TemporalEventCorrelator(repo)
    for rid_prefix, zid, desc in (
        ("pub", "zone_loading_bay", "White Ford Transit delivery van at loading bay."),
        ("ent", "zone_entrance", "Blue Ford F150 pickup truck at main entrance."),
    ):
        for suffix in ("a", "b"):
            rid = f"{rid_prefix}_{suffix}"
            repo.create_patrol_run(
                PatrolRun(
                    run_id=rid,
                    video_path=f"{rid}.mp4",
                    video_origin="observed_video",
                    telemetry_origin="none",
                    fps_source=1.0,
                    fps_analyzed=1.0,
                    status="completed",
                )
            )
            repo.create_frame(Frame(frame_id=f"{rid}_f00000", run_id=rid, frame_index=0, timestamp_sec=0.0))
            obs = UnifiedObservation(
                observation_id=f"obs_{rid}",
                run_id=rid,
                frame_id=f"{rid}_f00000",
                timestamp_sec=0.0,
                source_type="text",
                object_label="truck",
                color="white" if rid_prefix == "pub" else "blue",
                vehicle_make_model="Ford Transit" if rid_prefix == "pub" else "Ford F-150",
                zone_id=zid,
                description=desc,
            )
            repo.add_observations([obs])
            step = correlator.process_observation(obs)
            assert all(a.rule_id != "RULE_REPEAT_ENTRY" for a in step.alert_outcome.alerts_created)


def test_analyst_greetings_and_unclear_inputs_do_not_retrieve_or_fabricate(
    repo: EventMemoryRepository,
) -> None:
    correlator = TemporalEventCorrelator(repo)
    scen = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "04_person_approaching_restricted.json"
    )
    ing = ingest_text_scenario(repo, scen, run_id="qa_greet_run")
    correlator.process_observations(ing.observations)

    agent = SecurityAnalystAgent(repo, settings=Settings(_env_file=None, GEMINI_API_KEY=""))

    for greeting in ("hi", "Hello!", "help", "good morning"):
        res = agent.ask(greeting, run_id="qa_greet_run")
        assert res.intent == "greeting_or_help"
        assert res.tool_calls == []
        assert res.cited_event_ids == []
        assert res.cited_alert_ids == []
        assert res.patrol_summary is None
        assert "try asking" in res.answer.lower()
        assert "restricted" not in res.answer.lower() or "restricted yard" in res.answer.lower()

    for unclear in ("tell me a joke", "how is the weather today?"):
        res = agent.ask(unclear, run_id="qa_greet_run")
        assert res.intent == "clarification_needed"
        assert res.tool_calls == []
        assert res.cited_event_ids == []
        assert res.cited_alert_ids == []
        assert res.patrol_summary is None
        assert "clarify" in res.answer.lower()

    # Factual security question still performs DB retrieval cleanly
    factual = agent.ask("What happened near the restricted area?", run_id="qa_greet_run")
    assert factual.has_sufficient_evidence is True
    assert len(factual.tool_calls) >= 1
    assert len(factual.cited_event_ids) >= 1
    assert len(factual.cited_alert_ids) == 1


def test_dashboard_patrol_and_investigation_counts_agree(qa_client: TestClient) -> None:
    # Populate diverse patrols: restricted entry (1 alert, 2 suppressed) + loitering (1 alert, 1 suppressed) + normal (0 alerts)
    qa_client.post("/api/scenarios/04_person_approaching_restricted/run", json={"run_id": "qa_c_rest"})
    qa_client.post("/api/scenarios/09_vehicle_loitering_entrance/run", json={"run_id": "qa_c_loit"})
    qa_client.post("/api/scenarios/01_normal_daytime_patrol/run", json={"run_id": "qa_c_norm"})

    dash = qa_client.get("/api/dashboard/summary").json()
    patrols = qa_client.get("/api/patrols").json()
    assert len(patrols) == dash["total_patrols"] == 3

    sum_patrol_alerts = 0
    sum_patrol_suppressed = 0
    sev_sum = {"critical": 0, "high": 0, "medium": 0, "low": 0}

    for run in patrols:
        rid = run["run_id"]
        p_detail = qa_client.get(f"/api/patrols/{rid}").json()
        p_alerts = qa_client.get(f"/api/patrols/{rid}/alerts").json()
        p_events = qa_client.get(f"/api/patrols/{rid}/events").json()

        assert p_detail["alerts_count"] == len(p_alerts)
        assert p_detail["suppressed_alerts_count"] == sum(a["suppressed_count"] for a in p_alerts)

        # Sum across events matches patrol alerts
        ev_alerts_total = 0
        for ev in p_events:
            ev_det = qa_client.get(f"/api/events/{ev['event_id']}").json()
            ev_alerts_total += len(ev_det["alerts"])
        assert ev_alerts_total == p_detail["alerts_count"]

        for sev, cnt in p_detail["severity_breakdown"].items():
            sev_sum[sev] = sev_sum.get(sev, 0) + cnt
        sum_patrol_alerts += p_detail["alerts_count"]
        sum_patrol_suppressed += p_detail["suppressed_alerts_count"]

    assert sum_patrol_alerts == dash["total_alerts"]
    assert sum_patrol_suppressed == dash["total_suppressed_alerts"]
    assert sev_sum == dash["severity_breakdown"]
    assert sum(dash["severity_breakdown"].values()) == dash["total_alerts"]
