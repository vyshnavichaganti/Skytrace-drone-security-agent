"""End-to-end API, policy, telemetry, analyst, and replay-idempotency tests for the 3 canonical YAML scenarios."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import PROJECT_ROOT, Settings
from backend.app.main import create_app


@pytest.fixture()
def canonical_client(tmp_path: Path) -> TestClient:
    """Isolated FastAPI client pointing at the project scenarios directory (including .yaml files)."""
    settings = Settings(
        _env_file=None,
        SKYTRACE_DB_PATH=tmp_path / "canonical_yaml_test.db",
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


def test_canonical_yaml_scenarios_discovered_by_api(canonical_client: TestClient) -> None:
    scenarios = canonical_client.get("/api/scenarios").json()
    names = {s["scenario_name"] for s in scenarios}
    assert {"01_night_loiter", "02_f150_repeat_entry", "03_normal_day"}.issubset(names)


def test_canonical_01_night_loiter_single_high_alert_analyst_and_retrieval(
    canonical_client: TestClient,
) -> None:
    resp = canonical_client.post("/api/scenarios/01_night_loiter/run", json={})
    assert resp.status_code == 200
    body = resp.json()
    run_id = body["run"]["run_id"]

    # Exactly ONE HIGH loitering alert at inclusive 300s threshold (after-hours consolidated cleanly)
    assert body["frames_count"] == 4
    assert body["observations_count"] == 4
    assert body["events_count"] == 1
    assert body["alerts_created_count"] == 1
    assert len(body["alerts"]) == 1

    alert = body["alerts"][0]
    assert alert["rule_id"] == "RULE_LOITERING"
    assert alert["severity"] == "high"
    assert alert["rule_trace"]["observed"]["policy"] == "main_gate_night_loiter"
    assert alert["rule_trace"]["observed"]["dwell_sec"] == pytest.approx(300.0)
    assert alert["rule_trace"]["thresholds"]["loiter_threshold_sec"] == pytest.approx(300.0)
    assert "RULE_AFTER_HOURS_ACTIVITY" in alert["rule_trace"].get("supporting_rules", [])

    # DB dashboard confirms 1 total alert (no duplicate after-hours alert row)
    dash = canonical_client.get("/api/dashboard/summary").json()
    assert dash["total_alerts"] == 1
    assert dash["severity_breakdown"]["high"] == 1

    # Frame retrieval by object and time window preserves IST timestamps and simulated telemetry
    frames = canonical_client.get(f"/api/patrols/{run_id}/frames").json()
    assert len(frames) == 4
    assert frames[0]["frame"]["wall_ts_utc"].endswith("+05:30")
    assert all(f["frame"]["telemetry_quality"] == "matched" for f in frames)
    assert all(f["frame"]["telemetry_sample_id"] is not None for f in frames)

    patrol_detail = canonical_client.get(f"/api/patrols/{run_id}").json()
    assert patrol_detail["run"]["telemetry_origin"] == "simulated_telemetry"

    obs_window = canonical_client.get(
        f"/api/patrols/{run_id}/observations",
        params={"object_label": "person", "start_ts_sec": 100.0, "end_ts_sec": 300.0},
    ).json()
    assert len(obs_window) == 3

    # Event DNA preserves triggered rules, chronological activity summary, and synchronized simulated telemetry
    evt_id = body["events"][0]["event_id"]
    dna = canonical_client.get(f"/api/events/{evt_id}/dna").json()
    assert {r["rule_id"] for r in dna["triggered_rules"]} >= {
        "RULE_LOITERING",
        "RULE_AFTER_HOURS_ACTIVITY",
    }
    assert dna["data_origin"]["telemetry_source"] == "simulated_telemetry"
    assert dna["telemetry"]["telemetry_quality"] == "matched"
    assert dna["telemetry"]["lat"] == pytest.approx(12.971605)
    assert dna["telemetry"]["lon"] == pytest.approx(77.594608)
    assert dna["telemetry"]["mean_altitude_m"] == pytest.approx(28.225)
    assert dna["telemetry"]["heading_deg"] == pytest.approx(180.0)
    assert dna["telemetry"]["drone_speed_mps"] == pytest.approx(0.4)

    # Analyst summary & evidence-grounded Q&A + human-authorized recommendations
    sum_res = canonical_client.post("/api/analyst/summary", json={"run_id": run_id})
    assert sum_res.status_code == 200
    s_body = sum_res.json()
    assert evt_id in s_body["cited_event_ids"]
    assert alert["alert_id"] in s_body["cited_alert_ids"]

    ask_res = canonical_client.post(
        "/api/analyst/ask",
        json={"question": "Why was a high alert triggered at the main gate?", "run_id": run_id},
    )
    assert ask_res.status_code == 200
    a_body = ask_res.json()
    assert a_body["has_sufficient_evidence"] is True
    assert alert["alert_id"] in a_body["cited_alert_ids"]
    assert len(a_body["recommended_actions"]) >= 1
    assert all(r["requires_human_authorization"] is True for r in a_body["recommended_actions"])


def test_canonical_02_f150_repeat_entry_departure_and_garage_alert(
    canonical_client: TestClient,
) -> None:
    resp = canonical_client.post("/api/scenarios/02_f150_repeat_entry/run", json={})
    assert resp.status_code == 200
    body = resp.json()
    run_id = body["run"]["run_id"]

    assert body["frames_count"] == 3
    assert body["events_count"] == 3  # loading arrival (09:00), loading departure (09:05), garage return (12:00)
    assert body["alerts_created_count"] == 1
    assert len(body["alerts"]) == 1

    alert = body["alerts"][0]
    assert alert["rule_id"] == "RULE_REPEAT_ENTRY"
    assert alert["rule_trace"]["zone_id"] == "zone_garage"
    assert alert["rule_trace"]["observed"]["visit_count"] == 2
    assert alert["rule_trace"]["observed"]["is_identity_verified"] is False

    # Chronological activity ordering, telemetry provenance & FTS/object filtering
    frames = canonical_client.get(f"/api/patrols/{run_id}/frames").json()
    assert [f["frame"]["timestamp_sec"] for f in frames] == [0.0, 300.0, 10800.0]
    assert all("+05:30" in f["frame"]["wall_ts_utc"] for f in frames)
    assert all(f["frame"]["telemetry_quality"] == "matched" for f in frames)
    assert all(f["frame"]["telemetry_sample_id"] is not None for f in frames)

    garage_evt = next(e for e in body["events"] if e["zone_id"] == "zone_garage")
    garage_dna = canonical_client.get(f"/api/events/{garage_evt['event_id']}/dna").json()
    assert garage_dna["data_origin"]["telemetry_source"] == "simulated_telemetry"
    assert garage_dna["telemetry"]["lat"] == pytest.approx(12.97145)
    assert garage_dna["telemetry"]["lon"] == pytest.approx(77.59442)
    assert garage_dna["telemetry"]["mean_altitude_m"] == pytest.approx(22.0)
    assert garage_dna["telemetry"]["heading_deg"] == pytest.approx(260.0)
    assert garage_dna["telemetry"]["drone_speed_mps"] == pytest.approx(1.8)

    trucks = canonical_client.get(
        f"/api/patrols/{run_id}/observations",
        params={"q": "F150", "object_label": "truck"},
    ).json()
    assert len(trucks) == 3

    # Analyst Q&A preserves candidate identity uncertainty & citations
    ask_res = canonical_client.post(
        "/api/analyst/ask",
        json={"question": "Did the same pickup truck appear earlier?", "run_id": run_id},
    )
    assert ask_res.status_code == 200
    a_body = ask_res.json()
    assert a_body["has_sufficient_evidence"] is True
    assert "unverified" in a_body["answer"].lower()
    assert len(a_body["recommended_actions"]) >= 1
    assert all(r["requires_human_authorization"] is True for r in a_body["recommended_actions"])


def test_canonical_03_normal_day_and_replay_idempotency_three_times(
    canonical_client: TestClient,
) -> None:
    run_ids: list[str] = []
    for idx in range(3):
        resp = canonical_client.post("/api/scenarios/03_normal_day/run", json={})
        assert resp.status_code == 200
        body = resp.json()
        run_ids.append(body["run"]["run_id"])
        assert body["alerts_created_count"] == 0
        assert body["alerts"] == []
        assert body["events_count"] == 2
        if idx == 0:
            assert body["run"]["video_origin"] == "synthetic_scenario"
            assert body["run"]["pipeline_metrics"]["is_replay"] is False
        else:
            assert body["run"]["video_origin"] == "synthetic_replay"
            assert body["run"]["pipeline_metrics"]["is_replay"] is True

    # Separate PatrolRun records with full persisted frames/obs/events, ZERO duplicate alerts
    assert len(set(run_ids)) == 3
    dash = canonical_client.get("/api/dashboard/summary").json()
    assert dash["total_patrols"] == 3
    assert dash["total_frames"] == 9
    assert dash["total_observations"] == 9
    assert dash["total_events"] == 6
    assert dash["total_alerts"] == 0
    assert dash["total_suppressed_alerts"] == 0
    for rid in run_ids:
        brief = dash["patrol_summaries_brief"][rid]
        assert brief["frames_count"] == 3
        assert brief["events_count"] == 2
        assert dash["patrol_latest_telemetry"].get(rid) is not None

    # Alert-producing scenario replayed 3 times persists frames/obs/events per patrol while deduplicating alerts
    loiter_run_ids: list[str] = []
    for idx in range(3):
        r_loiter = canonical_client.post("/api/scenarios/01_night_loiter/run", json={})
        assert r_loiter.status_code == 200
        lb = r_loiter.json()
        loiter_run_ids.append(lb["run"]["run_id"])
        assert lb["frames_count"] == 4
        assert lb["observations_count"] == 4
        assert lb["events_count"] == 1
        if idx == 0:
            assert lb["alerts_created_count"] == 1
            assert lb["suppressed_alerts_count"] == 0
        else:
            assert lb["alerts_created_count"] == 0
            assert lb["suppressed_alerts_count"] == 1

    dash_after = canonical_client.get("/api/dashboard/summary").json()
    assert dash_after["total_patrols"] == 6
    assert dash_after["total_frames"] == 21  # 3*3 normal_day + 3*4 night_loiter
    assert dash_after["total_observations"] == 21
    assert dash_after["total_events"] == 9  # 3*2 from normal_day + 3*1 from night_loiter
    assert dash_after["total_alerts"] == 1  # single HIGH night loiter alert only
    assert dash_after["total_suppressed_alerts"] == 2
    for rid in loiter_run_ids:
        brief = dash_after["patrol_summaries_brief"][rid]
        assert brief["frames_count"] == 4
        assert brief["events_count"] == 1
        assert dash_after["patrol_latest_telemetry"].get(rid) is not None


def test_main_gate_night_loiter_boundary_and_unrelated_after_hours_preserved(
    tmp_path: Path,
) -> None:
    from backend.app.alerts.engine import AlertEngine
    from backend.app.event_engine.correlator import TemporalEventCorrelator
    from backend.app.memory.repository import EventMemoryRepository
    from backend.app.perception.text_perceiver import TextScenario, TextScenarioFrame, ingest_text_scenario

    repo = EventMemoryRepository(tmp_path / "night_boundary.db")
    correlator = TemporalEventCorrelator(repo, alert_engine=AlertEngine(repo))

    # 299s at main_gate (00:01..00:05:59 IST) must NOT trigger 300s HIGH night loiter
    scen_under = TextScenario(
        scenario_id="night_under_300",
        title="Under 300s main gate",
        category="night_loiter_boundary",
        fps_simulated=0.5,
        frames=[
            TextScenarioFrame(
                frame_index=0,
                timestamp_sec=0.0,
                wall_ts_utc="2026-12-01T00:01:00+05:30",
                zone_id="main_gate",
                description="Person wearing a dark coat standing near main gate.",
            ),
            TextScenarioFrame(
                frame_index=1,
                timestamp_sec=100.0,
                wall_ts_utc="2026-12-01T00:02:40+05:30",
                zone_id="main_gate",
                description="Person wearing a dark coat standing near main gate.",
            ),
            TextScenarioFrame(
                frame_index=2,
                timestamp_sec=200.0,
                wall_ts_utc="2026-12-01T00:04:20+05:30",
                zone_id="main_gate",
                description="Person wearing a dark coat standing near main gate.",
            ),
            TextScenarioFrame(
                frame_index=3,
                timestamp_sec=299.0,
                wall_ts_utc="2026-12-01T00:05:59+05:30",
                zone_id="main_gate",
                description="Person wearing a dark coat standing near main gate.",
            ),
        ],
    )
    ing_under = ingest_text_scenario(repo, scen_under, run_id="run_under_300")
    res_under = correlator.process_observations(ing_under.observations)
    assert all(a.rule_id != "RULE_LOITERING" for a in res_under.alerts_created)
    # Unrelated after-hours activity still fires once when night loiter didn't reach 300s
    assert len(res_under.alerts_created) == 1
    assert res_under.alerts_created[0].rule_id == "RULE_AFTER_HOURS_ACTIVITY"

    # Unrelated zone/class after-hours activity still triggers independently
    scen_other = TextScenario(
        scenario_id="other_after_hours",
        title="Car at north perimeter at 23:30 IST",
        category="after_hours",
        fps_simulated=0.5,
        frames=[
            TextScenarioFrame(
                frame_index=0,
                timestamp_sec=0.0,
                wall_ts_utc="2026-12-01T23:30:00+05:30",
                zone_id="zone_perimeter_north",
                description="Black sedan driving near the north perimeter.",
            )
        ],
    )
    ing_other = ingest_text_scenario(repo, scen_other, run_id="run_other_ah")
    res_other = correlator.process_observations(ing_other.observations)
    assert any(a.rule_id == "RULE_AFTER_HOURS_ACTIVITY" for a in res_other.alerts_created)


def test_idempotency_is_source_scoped_not_global_across_new_patrols(tmp_path: Path) -> None:
    scenarios_dir = tmp_path / "scoped_scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    f150_yaml = (
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "02_f150_repeat_entry.yaml"
    ).read_text(encoding="utf-8")
    (scenarios_dir / "02_f150_repeat_entry.yaml").write_text(f150_yaml, encoding="utf-8")
    (scenarios_dir / "02b_new_f150_patrol.yaml").write_text(
        """scenario_id: sim_02b_new_f150_patrol
title: Genuinely New Patrol Observing Same Vehicle
category: new_patrol_check
description: Different source recording observing the same Blue Ford F-150.
fps_simulated: 0.5
frames:
  - frame_index: 0
    timestamp_sec: 0.0
    wall_ts_utc: "2026-12-01T14:00:00+05:30"
    zone_id: zone_garage
    description: "Blue Ford F-150 pickup truck parked in the garage."
""",
        encoding="utf-8",
    )

    cfg = Settings(
        _env_file=None,
        SKYTRACE_DB_PATH=tmp_path / "scoped_idem.db",
        SKYTRACE_VIDEOS_DIR=tmp_path / "videos",
        SKYTRACE_SIMULATED_DIR=tmp_path / "sim",
        SKYTRACE_ARTIFACTS_DIR=tmp_path / "artifacts",
        SKYTRACE_ZONES_CONFIG=PROJECT_ROOT / "backend" / "config" / "zones.yaml",
        SKYTRACE_RULES_CONFIG=PROJECT_ROOT / "backend" / "config" / "rules.yaml",
        GEMINI_API_KEY="",
    )
    with TestClient(create_app(cfg, scenarios_dir=scenarios_dir)) as client:
        # 1. Run 02_f150_repeat_entry twice -> 2 persisted PatrolRun records, 1 active alert + 1 suppressed
        r1 = client.post("/api/scenarios/02_f150_repeat_entry/run", json={}).json()
        r2 = client.post("/api/scenarios/02_f150_repeat_entry/run", json={}).json()
        assert r1["run"]["run_id"] != r2["run"]["run_id"]
        assert r2["run"]["pipeline_metrics"]["is_replay"] is True
        assert r2["frames_count"] == 3
        assert r2["observations_count"] == 3
        assert r2["events_count"] == 3
        assert r2["alerts_created_count"] == 0
        assert r2["suppressed_alerts_count"] == 1

        d_mid = client.get("/api/dashboard/summary").json()
        assert d_mid["total_patrols"] == 2
        assert d_mid["total_frames"] == 6
        assert d_mid["total_observations"] == 6
        assert d_mid["total_events"] == 6
        assert d_mid["total_alerts"] == 1
        assert d_mid["total_suppressed_alerts"] == 1

        # 2. Run genuinely new patrol with different scenario_id containing the same Blue Ford F-150
        r_new = client.post("/api/scenarios/02b_new_f150_patrol/run", json={}).json()
        assert r_new["run"]["pipeline_metrics"]["is_replay"] is False
        assert r_new["frames_count"] == 1
        assert r_new["observations_count"] == 1
        assert r_new["events_count"] == 1

        d_after = client.get("/api/dashboard/summary").json()
        assert d_after["total_patrols"] == 3
        assert d_after["total_frames"] == 7
        assert d_after["total_observations"] == 7
        assert d_after["total_events"] == 7


def test_numeric_simulated_telemetry_synchronization_via_api(tmp_path: Path) -> None:
    scenarios_dir = tmp_path / "num_tel_scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    (scenarios_dir / "tel_check.yaml").write_text(
        """scenario_id: sim_tel_numeric_check
title: Numeric Simulated Telemetry Sync Check
category: telemetry_sync
description: Verifies numeric telemetry fields synchronize and return cleanly via API.
fps_simulated: 0.5
telemetry_samples:
  - timestamp_sec: 0.0
    lat: 12.9716
    lon: 77.5946
    alt_m: 32.5
    heading_deg: 90.0
    speed_mps: 1.5
    battery_pct: 84.0
    camera_zone_hint: zone_entrance
    data_origin: simulated_telemetry
frames:
  - frame_index: 0
    timestamp_sec: 0.0
    wall_ts_utc: "2026-12-01T11:00:00+05:30"
    zone_id: zone_entrance
    description: "Daytime: Silver Toyota Camry passing main entrance."
""",
        encoding="utf-8",
    )

    cfg = Settings(
        _env_file=None,
        SKYTRACE_DB_PATH=tmp_path / "tel_num.db",
        SKYTRACE_VIDEOS_DIR=tmp_path / "videos",
        SKYTRACE_SIMULATED_DIR=tmp_path / "sim",
        SKYTRACE_ARTIFACTS_DIR=tmp_path / "artifacts",
        SKYTRACE_ZONES_CONFIG=PROJECT_ROOT / "backend" / "config" / "zones.yaml",
        SKYTRACE_RULES_CONFIG=PROJECT_ROOT / "backend" / "config" / "rules.yaml",
        GEMINI_API_KEY="",
    )
    with TestClient(create_app(cfg, scenarios_dir=scenarios_dir)) as client:
        res = client.post("/api/scenarios/tel_check/run", json={}).json()
        assert res["run"]["telemetry_origin"] == "simulated_telemetry"
        evt_id = res["events"][0]["event_id"]
        dna = client.get(f"/api/events/{evt_id}/dna").json()
        assert dna["data_origin"]["telemetry_source"] == "simulated_telemetry"
        assert dna["telemetry"]["telemetry_quality"] == "matched"
        assert dna["telemetry"]["lat"] == pytest.approx(12.9716)
        assert dna["telemetry"]["lon"] == pytest.approx(77.5946)
        assert dna["telemetry"]["mean_altitude_m"] == pytest.approx(32.5)
        assert dna["telemetry"]["heading_deg"] == pytest.approx(90.0)
        assert dna["telemetry"]["drone_speed_mps"] == pytest.approx(1.5)


def test_canonical_yaml_telemetry_persisted_in_db_patrol_and_frame_logs(
    tmp_path: Path,
) -> None:
    from backend.app.memory.repository import EventMemoryRepository
    from backend.app.perception.text_perceiver import load_text_scenario

    db_path = tmp_path / "canonical_tel_db.db"
    cfg = Settings(
        _env_file=None,
        SKYTRACE_DB_PATH=db_path,
        SKYTRACE_VIDEOS_DIR=tmp_path / "videos",
        SKYTRACE_SIMULATED_DIR=PROJECT_ROOT / "data" / "simulated",
        SKYTRACE_ARTIFACTS_DIR=tmp_path / "artifacts",
        SKYTRACE_ZONES_CONFIG=PROJECT_ROOT / "backend" / "config" / "zones.yaml",
        SKYTRACE_RULES_CONFIG=PROJECT_ROOT / "backend" / "config" / "rules.yaml",
        GEMINI_API_KEY="",
    )
    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"

    expected_counts = {
        "01_night_loiter": (4, 92.0, 28.0),
        "02_f150_repeat_entry": (3, 94.0, 26.5),
        "03_normal_day": (3, 96.0, 30.0),
    }

    run_ids: dict[str, str] = {}
    with TestClient(create_app(cfg, scenarios_dir=scenarios_dir)) as client:
        for name, (sample_count, _bat0, _alt0) in expected_counts.items():
            scen = load_text_scenario(scenarios_dir / f"{name}.yaml")
            assert len(scen.telemetry_samples) == sample_count
            res = client.post(f"/api/scenarios/{name}/run", json={}).json()
            rid = res["run"]["run_id"]
            run_ids[name] = rid
            assert res["run"]["telemetry_origin"] == "simulated_telemetry"

            # Verify patrol & frame logs via API
            patrol_res = client.get(f"/api/patrols/{rid}").json()
            assert patrol_res["run"]["telemetry_origin"] == "simulated_telemetry"
            frames_res = client.get(f"/api/patrols/{rid}/frames").json()
            assert len(frames_res) == len(scen.frames)
            assert all(fr["frame"]["telemetry_quality"] == "matched" for fr in frames_res)
            assert all(fr["frame"]["telemetry_sample_id"] is not None for fr in frames_res)

        dash = client.get("/api/dashboard/summary").json()
        assert len(dash["recent_patrols"]) == 3
        assert all(p["telemetry_origin"] == "simulated_telemetry" for p in dash["recent_patrols"])

    # Verify raw SQLite persisted telemetry rows (including battery_pct, lat, lon, alt_m, heading, speed)
    repo = EventMemoryRepository(db_path)
    for name, (sample_count, bat0, alt0) in expected_counts.items():
        stored = repo.list_telemetry_samples(run_ids[name])
        assert len(stored) == sample_count
        assert stored[0].battery_pct == pytest.approx(bat0)
        assert stored[0].alt_m == pytest.approx(alt0)
        assert all(s.data_origin == "simulated_telemetry" for s in stored)
        assert all(
            s.lat is not None and s.lon is not None and s.alt_m is not None
            and s.heading_deg is not None and s.speed_mps is not None and s.battery_pct is not None
            for s in stored
        )


def test_canonical_telemetry_ui_api_grouping_and_f150_search_consistency(
    canonical_client: TestClient,
    tmp_path: Path,
) -> None:
    from backend.app.agents.tools import ReadOnlyAnalystToolkit
    from backend.app.event_engine.correlator import TemporalEventCorrelator
    from backend.app.memory.repository import EventMemoryRepository
    from backend.app.perception.text_perceiver import TextScenario, ingest_text_scenario, load_text_scenario

    # 1. Scenario dropdown ordering & unambiguous unique titles
    scenarios = canonical_client.get("/api/scenarios").json()
    assert [s["scenario_name"] for s in scenarios[:3]] == [
        "01_night_loiter",
        "02_f150_repeat_entry",
        "03_normal_day",
    ]
    assert all(s["group"] == "canonical" for s in scenarios[:3])
    assert all(s["group"] == "evaluation" for s in scenarios[3:])
    titles = [s["title"] for s in scenarios]
    assert len(titles) == len(set(titles))

    # 2. All 3 canonical scenarios yield telemetry_quality == "matched" + numeric telemetry on frame API & Event DNA
    expected_clocks = {
        "01_night_loiter": ["00:01", "00:03", "00:05", "00:06"],
        "02_f150_repeat_entry": ["09:00", "09:05", "12:00"],
        "03_normal_day": ["10:00", "10:02", "10:04"],
    }
    for name in ("01_night_loiter", "02_f150_repeat_entry", "03_normal_day"):
        run_body = canonical_client.post(f"/api/scenarios/{name}/run", json={}).json()
        rid = run_body["run"]["run_id"]
        frames_res = canonical_client.get(f"/api/patrols/{rid}/frames").json()
        assert frames_res
        assert all(fr["frame"]["telemetry_quality"] == "matched" for fr in frames_res)
        assert [fr["frame"]["wall_ts_utc"].split("T")[1][:5] for fr in frames_res] == expected_clocks[name]
        for fr in frames_res:
            tel = fr["telemetry"]
            assert tel is not None
            assert tel["data_origin"] == "simulated_telemetry"
            assert tel["lat"] is not None and tel["lon"] is not None
            assert tel["alt_m"] is not None
            assert tel["battery_pct"] is not None
            assert tel["heading_deg"] is not None

        for evt in run_body["events"]:
            dna = canonical_client.get(f"/api/events/{evt['event_id']}/dna").json()
            assert dna["telemetry"]["telemetry_quality"] == "matched"
            assert dna["telemetry"]["lat"] is not None
            assert dna["telemetry"]["lon"] is not None
            assert dna["telemetry"]["mean_altitude_m"] is not None
            assert dna["telemetry"]["battery_pct"] is not None
            assert dna["telemetry"]["heading_deg"] is not None

    # No-telemetry evaluation scenario honestly preserves missing telemetry & missing wall clock (never fabricated)
    no_tel_body = canonical_client.post("/api/scenarios/01_normal_daytime_patrol/run", json={}).json()
    no_tel_frames = canonical_client.get(
        f"/api/patrols/{no_tel_body['run']['run_id']}/frames"
    ).json()
    assert all(fr["frame"]["telemetry_quality"] == "missing" for fr in no_tel_frames)
    assert all(fr["frame"]["wall_ts_utc"] is None for fr in no_tel_frames)
    assert all(fr["telemetry"] is None for fr in no_tel_frames)

    dash = canonical_client.get("/api/dashboard/summary").json()
    assert len(dash["patrol_latest_telemetry"]) == 3
    assert no_tel_body["run"]["run_id"] not in dash["patrol_latest_telemetry"]

    # 3. F150 and F-150 search parity across frames and correlated events
    repo = EventMemoryRepository(tmp_path / "f150_search.db")
    correlator = TemporalEventCorrelator(repo)
    ing_hyphen = ingest_text_scenario(
        repo,
        load_text_scenario(PROJECT_ROOT / "data" / "simulated" / "scenarios" / "02_f150_repeat_entry.yaml"),
        run_id="r_hyphen",
    )
    correlator.process_observations(ing_hyphen.observations)
    ing_plain = ingest_text_scenario(
        repo,
        TextScenario(
            scenario_id="f150_no_hyphen",
            title="F150 Search Parity",
            category="eval",
            frames=[
                {
                    "frame_index": 0,
                    "timestamp_sec": 0.0,
                    "zone_id": "zone_garage",
                    "description": "Blue Ford F150 pickup truck parked in garage.",
                }
            ],
        ),
        run_id="r_nohyphen",
    )
    correlator.process_observations(ing_plain.observations)

    tk = ReadOnlyAnalystToolkit(repo)
    fr_no = tk.search_frames(query="F150")
    fr_dash = tk.search_frames(query="F-150")
    assert fr_no["count"] == 4
    assert fr_no["observation_ids"] == fr_dash["observation_ids"]
    assert fr_no["frame_ids"] == fr_dash["frame_ids"]
    assert fr_no["results"] == fr_dash["results"]

    ev_no = tk.query_events(query="F150")
    ev_dash = tk.query_events(query="F-150")
    assert ev_no["count"] >= 2
    assert ev_no["event_ids"] == ev_dash["event_ids"]


def test_seed_demo_script_fresh_idempotent_and_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from backend.app.memory.repository import EventMemoryRepository
    from scripts.seed_demo import seed_canonical_demo

    # Snapshot real primary DB stat if present so we prove it is untouched
    primary_db = PROJECT_ROOT / "data" / "skytrace.db"
    primary_stat_before = (
        (primary_db.stat().st_size, primary_db.stat().st_mtime_ns)
        if primary_db.exists()
        else None
    )

    demo_db = tmp_path / "demo.db"
    monkeypatch.setenv("SKYTRACE_DB_PATH", str(demo_db))
    first = seed_canonical_demo(reset=True)
    stdout_first = capsys.readouterr().out

    assert first["db_path"] == str(demo_db.resolve())
    assert first["seeded"] == [
        "01_night_loiter.yaml",
        "02_f150_repeat_entry.yaml",
        "03_normal_day.yaml",
    ]
    assert first["total_patrols"] == 3
    assert first["total_frames"] == 10
    assert first["total_observations"] == 10
    assert first["total_events"] == 6
    assert first["total_alerts"] == 2
    assert first["telemetry_quality_counts"] == {"matched": 10}

    alerts = first["alerts"]
    assert {(a["rule_id"], a["severity"]) for a in alerts} == {
        ("RULE_LOITERING", "high"),
        ("RULE_REPEAT_ENTRY", "medium"),
    }
    # Normal-day patrol emits zero alerts
    repo = EventMemoryRepository(demo_db)
    normal_run = repo.find_canonical_patrol_for_scenario("sim_03_normal_day")
    assert normal_run is not None
    assert repo.list_alerts(run_id=normal_run.run_id) == []

    # Verify F-150 repeat-entry entity candidate history preserves unverified uncertainty
    truck_entities = repo.list_entities(object_label="truck", limit=50)
    f150_ent = next(e for e in truck_entities if e.canonical_attributes.get("color") == "blue")
    assert f150_ent.visit_count == 2
    assert any(
        eh["entity_id"] == f150_ent.entity_id and eh["is_identity_verified"] is False
        for eh in first["entity_histories"]
    )

    # Verify printed summary contains all required fields
    for required_token in (
        "Patrols:",
        "Frames:",
        "Observations:",
        "Events:",
        "Alerts:",
        "Telemetry Quality:",
        "RULE_LOITERING",
        "severity=high",
        "RULE_REPEAT_ENTRY",
        "severity=medium",
        "created_at=",
        "event_window=",
        "Entity Candidate History:",
        "verified=False",
    ):
        assert required_token in stdout_first

    # Repeated execution is idempotent (no duplicate patrols/frames/obs/events/alerts)
    second = seed_canonical_demo(reset=False)
    assert second["seeded"] == []
    assert second["skipped"] == [
        "01_night_loiter.yaml",
        "02_f150_repeat_entry.yaml",
        "03_normal_day.yaml",
    ]
    assert second["total_patrols"] == 3
    assert second["total_frames"] == 10
    assert second["total_observations"] == 10
    assert second["total_events"] == 6
    assert second["total_alerts"] == 2

    # Safety guard: refusing primary data/skytrace.db both explicitly and via SKYTRACE_DB_PATH
    with pytest.raises(ValueError, match="Refusing to modify primary database"):
        seed_canonical_demo(primary_db)
    monkeypatch.setenv("SKYTRACE_DB_PATH", str(primary_db))
    with pytest.raises(ValueError, match="Refusing to modify primary database"):
        seed_canonical_demo()

    if primary_stat_before is not None:
        assert (primary_db.stat().st_size, primary_db.stat().st_mtime_ns) == primary_stat_before


def test_different_scenarios_do_not_share_global_replay_state(tmp_path: Path) -> None:
    """Replaying one scenario must not block or suppress different scenarios via global replay state."""
    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"
    cfg = Settings(
        _env_file=None,
        SKYTRACE_DB_PATH=tmp_path / "per_scenario_replay.db",
        SKYTRACE_VIDEOS_DIR=tmp_path / "videos",
        SKYTRACE_SIMULATED_DIR=PROJECT_ROOT / "data" / "simulated",
        SKYTRACE_ARTIFACTS_DIR=tmp_path / "artifacts",
        SKYTRACE_ZONES_CONFIG=PROJECT_ROOT / "backend" / "config" / "zones.yaml",
        SKYTRACE_RULES_CONFIG=PROJECT_ROOT / "backend" / "config" / "rules.yaml",
        GEMINI_API_KEY="",
    )
    with TestClient(create_app(cfg, scenarios_dir=scenarios_dir)) as client:
        # Run and replay 03_normal_day multiple times first
        n1 = client.post("/api/scenarios/03_normal_day/run", json={}).json()
        n2 = client.post("/api/scenarios/03_normal_day/run", json={}).json()
        assert n1["run"]["pipeline_metrics"]["is_replay"] is False
        assert n2["run"]["pipeline_metrics"]["is_replay"] is True

        # Subsequent distinct scenarios must still execute independently (not treated as replays)
        l1 = client.post("/api/scenarios/01_night_loiter/run", json={}).json()
        f1 = client.post("/api/scenarios/02_f150_repeat_entry/run", json={}).json()
        assert l1["run"]["pipeline_metrics"]["is_replay"] is False
        assert f1["run"]["pipeline_metrics"]["is_replay"] is False
        assert l1["alerts_created_count"] == 1
        assert f1["alerts_created_count"] == 1

        # Replaying all three persists full patrol frames/obs/events while suppressing duplicate alerts
        l2 = client.post("/api/scenarios/01_night_loiter/run", json={}).json()
        f2 = client.post("/api/scenarios/02_f150_repeat_entry/run", json={}).json()
        assert l2["run"]["pipeline_metrics"]["is_replay"] is True
        assert f2["run"]["pipeline_metrics"]["is_replay"] is True
        assert l2["frames_count"] == 4 and l2["events_count"] == 1 and l2["alerts_created_count"] == 0
        assert f2["frames_count"] == 3 and f2["events_count"] == 3 and f2["alerts_created_count"] == 0

        dash = client.get("/api/dashboard/summary").json()
        assert dash["total_patrols"] == 6
        assert dash["total_frames"] == 20
        assert dash["total_observations"] == 20
        assert dash["total_events"] == 12
        assert dash["total_alerts"] == 2
        assert dash["total_suppressed_alerts"] == 2


def test_replayed_scenario_persists_frames_telemetry_events_matching_dashboard_and_patrol_explorer(
    tmp_path: Path,
) -> None:
    """Regression: re-running a seeded scenario must never create a 0-frame / Telemetry-missing patrol."""
    from scripts.seed_demo import seed_canonical_demo

    demo_db = tmp_path / "replay_regression.db"
    seed_canonical_demo(db_path=demo_db, reset=True)

    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"
    cfg = Settings(
        _env_file=None,
        SKYTRACE_DB_PATH=demo_db,
        SKYTRACE_VIDEOS_DIR=tmp_path / "videos",
        SKYTRACE_SIMULATED_DIR=PROJECT_ROOT / "data" / "simulated",
        SKYTRACE_ARTIFACTS_DIR=tmp_path / "artifacts",
        SKYTRACE_ZONES_CONFIG=PROJECT_ROOT / "backend" / "config" / "zones.yaml",
        SKYTRACE_RULES_CONFIG=PROJECT_ROOT / "backend" / "config" / "rules.yaml",
        GEMINI_API_KEY="",
    )
    with TestClient(create_app(cfg, scenarios_dir=scenarios_dir)) as client:
        before = client.get("/api/dashboard/summary").json()
        assert (before["total_patrols"], before["total_frames"], before["total_observations"], before["total_events"], before["total_alerts"]) == (3, 10, 10, 6, 2)

        # Replay 01_night_loiter twice after canonical seeding
        replay_ids: list[str] = []
        for idx in range(2):
            resp = client.post("/api/scenarios/01_night_loiter/run", json={})
            assert resp.status_code == 200
            body = resp.json()
            rid = body["run"]["run_id"]
            replay_ids.append(rid)

            assert body["frames_count"] == 4
            assert body["observations_count"] == 4
            assert body["events_count"] == 1
            assert body["alerts_created_count"] == 0
            assert body["suppressed_alerts_count"] == 1

            # Verify Patrol Explorer & sub-endpoints reflect exact persisted DB records
            p_detail = client.get(f"/api/patrols/{rid}").json()
            p_frames = client.get(f"/api/patrols/{rid}/frames").json()
            p_obs = client.get(f"/api/patrols/{rid}/observations").json()
            p_events = client.get(f"/api/patrols/{rid}/events").json()
            p_alerts = client.get(f"/api/patrols/{rid}/alerts").json()

            assert p_detail["frames_count"] == len(p_frames) == 4
            assert p_detail["observations_count"] == len(p_obs) == 4
            assert p_detail["events_count"] == len(p_events) == 1
            assert p_detail["alerts_count"] == len(p_alerts) == 0
            assert all(f["frame"]["telemetry_quality"] == "matched" for f in p_frames)
            assert all(f["telemetry"] is not None for f in p_frames)
            assert {r["rule_id"] for r in p_events[0]["dna"]["triggered_rules"]} >= {
                "RULE_LOITERING",
                "RULE_AFTER_HOURS_ACTIVITY",
            }

            dash = client.get("/api/dashboard/summary").json()
            brief = dash["patrol_summaries_brief"][rid]
            assert brief["frames_count"] == 4
            assert brief["events_count"] == 1
            assert brief["alerts_count"] == 0
            assert brief["first_wall_ts_utc"] is not None
            assert dash["patrol_latest_telemetry"].get(rid) is not None
            assert dash["total_patrols"] == 4 + idx
            assert dash["total_frames"] == 14 + idx * 4
            assert dash["total_observations"] == 14 + idx * 4
            assert dash["total_events"] == 7 + idx
            assert dash["total_alerts"] == 2
            assert dash["total_suppressed_alerts"] == idx + 1

        # Running a DIFFERENT scenario afterward runs independently and emits its own alert
        other = client.post("/api/scenarios/04_person_approaching_restricted/run", json={})
        assert other.status_code == 200
        ob = other.json()
        assert ob["run"]["pipeline_metrics"]["is_replay"] is False
        assert ob["frames_count"] == 3
        assert ob["observations_count"] == 4  # person(f0) + person,backpack(f1) + person(f2)
        assert ob["events_count"] == 2  # person + backpack events
        assert ob["alerts_created_count"] == 1
        assert ob["suppressed_alerts_count"] == 2  # 2 repeat observations suppressed on alert

        final_dash = client.get("/api/dashboard/summary").json()
        assert final_dash["total_patrols"] == 6
        assert final_dash["total_frames"] == 21
        assert final_dash["total_observations"] == 22
        assert final_dash["total_events"] == 10
        assert final_dash["total_alerts"] == 3
        assert final_dash["total_suppressed_alerts"] == 4
