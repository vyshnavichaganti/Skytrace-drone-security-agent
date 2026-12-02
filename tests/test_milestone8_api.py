"""Milestone 8 tests: FastAPI endpoints, scenarios, Event DNA, analyst read-only API, and errors."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import PROJECT_ROOT, Settings
from backend.app.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Create an isolated FastAPI TestClient backed by a temporary SQLite database."""
    settings = Settings(
        _env_file=None,
        SKYTRACE_DB_PATH=tmp_path / "api_test.db",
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
    with TestClient(app) as tc:
        yield tc


def test_health_and_empty_dashboard_summary(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database_ok"] is True
    assert body["fts5_ok"] is True
    assert body["llm_configured"] is False
    assert body["analyst_mode"] == "deterministic_fallback"
    assert body["available_scenarios_count"] >= 9

    dash = client.get("/api/dashboard/summary")
    assert dash.status_code == 200
    d = dash.json()
    assert d["total_patrols"] == 0
    assert d["total_frames"] == 0
    assert d["total_observations"] == 0
    assert d["total_events"] == 0
    assert d["total_alerts"] == 0
    assert d["recent_alerts"] == []
    assert len(d["available_scenarios"]) >= 9


def test_scenario_execution_patrol_explorer_event_dna_and_reviews(client: TestClient) -> None:
    # Run vehicle loitering scenario via API
    run_res = client.post(
        "/api/scenarios/09_vehicle_loitering_entrance/run",
        json={"run_id": "api_loiter_01"},
    )
    assert run_res.status_code == 200
    payload = run_res.json()
    assert payload["run"]["run_id"] == "api_loiter_01"
    assert payload["frames_count"] == 5
    assert payload["observations_count"] == 5
    assert payload["events_count"] == 1
    assert payload["alerts_created_count"] >= 1

    # Duplicate explicit run_id rejected cleanly with 409
    dup = client.post(
        "/api/scenarios/09_vehicle_loitering_entrance/run",
        json={"run_id": "api_loiter_01"},
    )
    assert dup.status_code == 409

    # Dashboard reflects actual stored counts
    dash = client.get("/api/dashboard/summary").json()
    assert dash["total_patrols"] == 1
    assert dash["total_frames"] == 5
    assert dash["total_observations"] == 5
    assert dash["total_events"] == 1
    assert dash["total_alerts"] >= 1

    # Patrol listing & detail
    patrols = client.get("/api/patrols").json()
    assert [p["run_id"] for p in patrols] == ["api_loiter_01"]

    detail = client.get("/api/patrols/api_loiter_01")
    assert detail.status_code == 200
    assert detail.json()["frames_count"] == 5

    # Frames (text frames have original descriptions and no fake frame_image_url)
    frames = client.get("/api/patrols/api_loiter_01/frames").json()
    assert len(frames) == 5
    assert frames[0]["frame_image_url"] is None
    assert "Blue truck" in frames[0]["descriptions"][0]

    # Observations with label & timestamp filters
    obs_all = client.get("/api/patrols/api_loiter_01/observations").json()
    assert len(obs_all) == 5
    obs_window = client.get(
        "/api/patrols/api_loiter_01/observations",
        params={"object_label": "truck", "start_ts_sec": 60, "end_ts_sec": 200},
    ).json()
    assert len(obs_window) == 3  # t=65.0, 130.0, 195.0

    # Events, Event DNA, Alerts, Entity History
    events = client.get("/api/patrols/api_loiter_01/events").json()
    assert len(events) == 1
    event_id = events[0]["event_id"]

    alerts = client.get("/api/patrols/api_loiter_01/alerts").json()
    assert any(a["rule_id"] == "RULE_LOITERING" for a in alerts)

    ev_detail = client.get(f"/api/events/{event_id}").json()
    assert ev_detail["event"]["event_id"] == event_id
    assert len(ev_detail["observations"]) == 5
    assert ev_detail["event"]["review_status"] == "unreviewed"

    dna = client.get(f"/api/events/{event_id}/dna").json()
    assert dna["event_id"] == event_id
    assert dna["review_status"]["history"] == []

    # Entity history endpoint preserves unverified identity disclaimer
    ent_id = dna["entity_references"][0]
    ent_hist = client.get(f"/api/entities/{ent_id}/history")
    assert ent_hist.status_code == 200
    eh = ent_hist.json()
    assert eh["is_identity_verified"] is False
    assert eh["entity"]["entity_id"] == ent_id

    # Human review recorded via explicit review endpoint
    rev = client.post(
        f"/api/events/{event_id}/review",
        json={"new_status": "confirmed", "reviewer": "sec_lead", "notes": "Verified on gate log."},
    )
    assert rev.status_code == 200
    assert rev.json()["new_status"] == "confirmed"


def test_analyst_endpoints_readonly_and_error_handling(client: TestClient) -> None:
    client.post(
        "/api/scenarios/04_person_approaching_restricted/run",
        json={"run_id": "api_rest_01"},
    )
    before = client.get("/api/dashboard/summary").json()

    ask_res = client.post(
        "/api/analyst/ask",
        json={
            "question": "What happened in the restricted area?",
            "run_id": "api_rest_01",
        },
    )
    assert ask_res.status_code == 200
    ask_body = ask_res.json()
    assert ask_body["mode_used"] == "deterministic_fallback"
    assert ask_body["has_sufficient_evidence"] is True
    assert len(ask_body["cited_event_ids"]) >= 1
    assert "RULE_RESTRICTED_ZONE_ENTRY" in ask_body["answer"]

    sum_res = client.post(
        "/api/analyst/summary",
        json={"run_id": "api_rest_01"},
    )
    assert sum_res.status_code == 200
    assert "RULE_RESTRICTED_ZONE_ENTRY" in sum_res.json()["answer"]

    # Confirm analyst endpoints were strictly read-only
    after = client.get("/api/dashboard/summary").json()
    assert (
        after["total_patrols"],
        after["total_frames"],
        after["total_observations"],
        after["total_events"],
        after["total_alerts"],
    ) == (
        before["total_patrols"],
        before["total_frames"],
        before["total_observations"],
        before["total_events"],
        before["total_alerts"],
    )

    # Error handling for unknown resources and invalid parameters
    assert client.get("/api/patrols/nonexistent_run").status_code == 404
    assert client.get("/api/events/nonexistent_evt/dna").status_code == 404
    assert client.get("/api/entities/nonexistent_ent/history").status_code == 404
    assert (
        client.get(
            "/api/patrols/api_rest_01/observations",
            params={"start_ts_sec": 50, "end_ts_sec": 10},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/scenarios/not_a_real_scenario/run",
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/scenarios/..bad_path/run",
        ).status_code
        == 400
    )
