"""Milestone 8 tests: FastAPI endpoints, scenarios, Event DNA, analyst read-only API, and errors."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import PROJECT_ROOT, Settings
from backend.app.main import create_app
from backend.app.schemas import Detection, Frame, ObjectTrack, PatrolRun, UnifiedObservation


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
    assert d["patrol_latest_telemetry"] == {}
    assert d["patrol_latest_telemetry_quality"] == {}
    assert len(d["available_scenarios"]) >= 9


def test_dashboard_latest_patrol_telemetry_and_missing_values(client: TestClient) -> None:
    available_run = "dashboard_telemetry_available"
    available_response = client.post(
        "/api/scenarios/01_night_loiter/run",
        json={"run_id": available_run},
    )
    assert available_response.status_code == 200

    dashboard = client.get("/api/dashboard/summary")
    assert dashboard.status_code == 200
    available = dashboard.json()
    latest = available["patrol_latest_telemetry"][available_run]
    assert latest["data_origin"] == "simulated_telemetry"
    assert latest["timestamp_sec"] == 300.0
    assert latest["battery_pct"] == 86.0
    assert latest["lat"] == pytest.approx(12.971605)
    assert latest["lon"] == pytest.approx(77.594608)
    assert latest["alt_m"] == 28.3
    assert latest["speed_mps"] == 0.4
    assert latest["heading_deg"] == 180.0
    assert available["patrol_latest_telemetry_quality"][available_run] == "matched"

    missing_run = "dashboard_telemetry_missing"
    missing_response = client.post(
        "/api/scenarios/08_incomplete_frame_info/run",
        json={"run_id": missing_run},
    )
    assert missing_response.status_code == 200

    missing_dashboard = client.get("/api/dashboard/summary")
    assert missing_dashboard.status_code == 200
    missing = missing_dashboard.json()
    assert missing["recent_patrols"][0]["run_id"] == missing_run
    assert missing_run not in missing["patrol_latest_telemetry"]
    assert missing["patrol_latest_telemetry_quality"][missing_run] == "missing"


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
    assert [frame["frame"]["frame_index"] for frame in frames] == sorted(
        frame["frame"]["frame_index"] for frame in frames
    )
    assert frames[0]["frame_image_url"] is None
    assert "Blue truck" in frames[0]["descriptions"][0]

    # Observations with label & timestamp filters
    obs_all = client.get("/api/patrols/api_loiter_01/observations").json()
    assert len(obs_all) == 5
    assert obs_all[0]["confidence"] is None
    assert obs_all[0]["tracker_id"] is None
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
    assert event_id in {ref for item in frames for ref in item["event_ids"]}
    loiter_alert_ids = {a["alert_id"] for a in alerts if a["event_id"] == event_id}
    assert loiter_alert_ids
    assert loiter_alert_ids.issubset(
        {ref for item in frames for ref in item["alert_ids"]}
    )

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


def test_patrol_explorer_track_evidence_missing_telemetry_and_empty_patrol(
    client: TestClient,
) -> None:
    repo = client.app.state.services.repo
    run_id = "patrol_track_evidence"
    repo.create_patrol_run(
        PatrolRun(
            run_id=run_id,
            video_path="recorded-input.mp4",
            video_origin="observed_video",
            telemetry_origin="none",
            fps_source=1.0,
            fps_analyzed=1.0,
            status="completed",
        )
    )
    frames = [
        Frame(frame_id=f"{run_id}_f{index}", run_id=run_id, frame_index=index, timestamp_sec=index * 2.0)
        for index in range(3)
    ]
    for frame in frames:
        repo.create_frame(frame)

    detections = [
        Detection(
            detection_id=f"{run_id}_d{index}",
            frame_id=frames[index].frame_id,
            run_id=run_id,
            tracker_id=7,
            class_name="vehicle",
            confidence=0.87,
            x1=0.1,
            y1=0.1,
            x2=0.5,
            y2=0.5,
        )
        for index in (0, 2)
    ]
    repo.add_detections(detections)
    repo.add_observations(
        [
            UnifiedObservation(
                observation_id=f"{run_id}_o{index}",
                run_id=run_id,
                frame_id=frames[index].frame_id,
                timestamp_sec=frames[index].timestamp_sec,
                source_type="visual",
                object_label="vehicle",
                confidence=0.87,
                confidence_tier="high",
                tracker_id=7,
                detection_id=f"{run_id}_d{index}",
            )
            for index in (0, 2)
        ]
    )
    repo.upsert_track(
        ObjectTrack(
            run_id=run_id,
            tracker_id=7,
            class_name="vehicle",
            first_ts_sec=0.0,
            last_ts_sec=4.0,
            frame_count=2,
            gap_count=1,
            continuity_score=0.6667,
        )
    )

    detail = client.get(f"/api/patrols/{run_id}")
    assert detail.status_code == 200
    track = detail.json()["tracks"][0]
    assert track["tracker_id"] == 7
    assert track["identity_scope"] == "intra_clip_tracker"
    assert track["first_frame_id"] == frames[0].frame_id
    assert track["last_frame_id"] == frames[2].frame_id
    assert track["appearance_count"] == 2
    assert track["gap_count"] == 1

    frame_items = client.get(f"/api/patrols/{run_id}/frames").json()
    assert [item["frame"]["frame_index"] for item in frame_items] == [0, 1, 2]
    assert all(item["frame"]["telemetry_quality"] == "missing" for item in frame_items)
    observations = client.get(f"/api/patrols/{run_id}/observations").json()
    assert all(item["tracker_id"] == 7 and item["confidence"] == 0.87 for item in observations)

    empty_run_id = "patrol_empty_frames"
    repo.create_patrol_run(
        PatrolRun(
            run_id=empty_run_id,
            video_path="empty-input.mp4",
            telemetry_origin="none",
            fps_source=1.0,
            fps_analyzed=1.0,
            status="completed",
        )
    )
    empty_frames = client.get(f"/api/patrols/{empty_run_id}/frames")
    assert empty_frames.status_code == 200
    assert empty_frames.json() == []
    empty_detail = client.get(f"/api/patrols/{empty_run_id}")
    assert empty_detail.status_code == 200
    assert empty_detail.json()["frames_count"] == 0
    assert empty_detail.json()["tracks"] == []


def test_alert_incident_lifecycle_transitions_and_persists_without_mutating_alert(
    client: TestClient,
) -> None:
    run_id = "incident_workflow_run"
    scenario = client.post(
        "/api/scenarios/01_night_loiter/run",
        json={"run_id": run_id},
    )
    assert scenario.status_code == 200
    original_alert = scenario.json()["alerts"][0]
    alert_id = original_alert["alert_id"]
    event_id = original_alert["event_id"]

    initial_detail = client.get(f"/api/events/{event_id}").json()
    initial_workflow = initial_detail["alert_incident_workflows"][alert_id]
    assert initial_workflow["status"] == "ACTIVE"
    assert initial_workflow["history"] == []

    assert client.get("/api/alerts/unknown_alert/workflow").status_code == 404
    assert (
        client.post(
            "/api/alerts/unknown_alert/workflow",
            json={"new_status": "ACKNOWLEDGED"},
        ).status_code
        == 404
    )

    invalid_initial = client.post(
        f"/api/alerts/{alert_id}/workflow",
        json={"new_status": "INVESTIGATING"},
    )
    assert invalid_initial.status_code == 409

    acknowledged = client.post(
        f"/api/alerts/{alert_id}/workflow",
        json={"new_status": "ACKNOWLEDGED"},
    )
    assert acknowledged.status_code == 200
    ack_workflow = acknowledged.json()
    assert ack_workflow["status"] == "ACKNOWLEDGED"
    assert ack_workflow["acknowledged_at"] is not None
    assert ack_workflow["history"][-1]["previous_status"] == "ACTIVE"

    invalid_resolve = client.post(
        f"/api/alerts/{alert_id}/workflow",
        json={"new_status": "RESOLVED"},
    )
    assert invalid_resolve.status_code == 409

    note = "Checked the gate access log; dispatch is not required."
    investigating = client.post(
        f"/api/alerts/{alert_id}/workflow",
        json={"new_status": "INVESTIGATING", "investigation_note": note},
    )
    assert investigating.status_code == 200
    investigating_workflow = investigating.json()
    assert investigating_workflow["status"] == "INVESTIGATING"
    assert investigating_workflow["investigating_at"] is not None
    assert investigating_workflow["investigation_note"] == note
    assert investigating_workflow["history"][-1]["note"] == note

    resolved = client.post(
        f"/api/alerts/{alert_id}/workflow",
        json={"new_status": "RESOLVED"},
    )
    assert resolved.status_code == 200
    resolved_workflow = resolved.json()
    assert resolved_workflow["status"] == "RESOLVED"
    assert resolved_workflow["resolved_at"] is not None
    assert resolved_workflow["investigation_note"] == note
    assert [entry["new_status"] for entry in resolved_workflow["history"]] == [
        "ACKNOWLEDGED",
        "INVESTIGATING",
        "RESOLVED",
    ]

    invalid_after_resolve = client.post(
        f"/api/alerts/{alert_id}/workflow",
        json={"new_status": "ACKNOWLEDGED"},
    )
    assert invalid_after_resolve.status_code == 409

    stored_alerts = client.get(f"/api/patrols/{run_id}/alerts").json()
    stored_alert = next(alert for alert in stored_alerts if alert["alert_id"] == alert_id)
    assert stored_alert["status"] == original_alert["status"]
    assert stored_alert["severity"] == original_alert["severity"]
    assert stored_alert["rule_trace"] == original_alert["rule_trace"]
    assert stored_alert["suppressed_count"] == original_alert["suppressed_count"]

    settings = client.app.state.services.settings
    reloaded_app = create_app(
        settings,
        scenarios_dir=PROJECT_ROOT / "data" / "simulated" / "scenarios",
    )
    with TestClient(reloaded_app) as reloaded_client:
        persisted = reloaded_client.get(f"/api/alerts/{alert_id}/workflow")
        assert persisted.status_code == 200
        persisted_workflow = persisted.json()
        assert persisted_workflow["status"] == "RESOLVED"
        assert persisted_workflow["investigation_note"] == note
        assert persisted_workflow["acknowledged_at"] == resolved_workflow["acknowledged_at"]
        assert persisted_workflow["investigating_at"] == resolved_workflow["investigating_at"]
        assert persisted_workflow["resolved_at"] == resolved_workflow["resolved_at"]
        persisted_detail = reloaded_client.get(f"/api/events/{event_id}").json()
        assert (
            persisted_detail["alert_incident_workflows"][alert_id]["history"]
            == resolved_workflow["history"]
        )
        assert persisted_detail["event"]["review_status"] == "unreviewed"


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
