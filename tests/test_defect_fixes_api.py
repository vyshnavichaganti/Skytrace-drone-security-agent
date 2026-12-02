"""FastAPI endpoint regression tests for Defect 1 (replay isolation), Defect 2 (RULE_REPEAT_ENTRY policy), and Defect 3 (small-talk branch)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.agents.analyst_agent import BaseAnalystLLM, SecurityAnalystAgent
from backend.app.config import PROJECT_ROOT, Settings
from backend.app.event_engine.zone_manager import ZoneManager
from backend.app.main import create_app
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.text_perceiver import load_text_scenario
from backend.app.schemas import NormalizedBBox, TelemetrySample, UnifiedObservation
from backend.app.telemetry.sync import TelemetrySynchronizer


def _write_scenario(path: Path, scenario_id: str, frames: list[dict]) -> None:
    payload = {
        "scenario_id": scenario_id,
        "title": scenario_id,
        "category": "regression_test",
        "description": f"API regression scenario {scenario_id}",
        "fps_simulated": 0.5,
        "frames": frames,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture()
def api_client(tmp_path: Path) -> TestClient:
    scenarios_dir = tmp_path / "scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)

    normal_src = (
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "01_normal_daytime_patrol.json"
    )
    (scenarios_dir / "01_normal_daytime_patrol.json").write_text(
        normal_src.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    _write_scenario(
        scenarios_dir / "white_van_loading_a.json",
        "white_van_loading_a",
        [
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_loading_bay",
                "description": "White Ford Transit delivery van stopped at the loading bay.",
            }
        ],
    )
    _write_scenario(
        scenarios_dir / "white_van_loading_b.json",
        "white_van_loading_b",
        [
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_loading_bay",
                "description": "White Ford Transit delivery van parked at the loading bay.",
            }
        ],
    )

    _write_scenario(
        scenarios_dir / "red_suv_entrance_a.json",
        "red_suv_entrance_a",
        [
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_entrance",
                "description": "Red Ford Explorer SUV parked at the main entrance.",
            }
        ],
    )
    _write_scenario(
        scenarios_dir / "red_suv_entrance_b.json",
        "red_suv_entrance_b",
        [
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_entrance",
                "description": "Red Ford Explorer SUV parked at the main entrance.",
            }
        ],
    )

    _write_scenario(
        scenarios_dir / "blue_truck_garage_a.json",
        "blue_truck_garage_a",
        [
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_garage",
                "description": "Blue Ford F150 parked in the garage.",
            }
        ],
    )
    _write_scenario(
        scenarios_dir / "blue_truck_garage_b.json",
        "blue_truck_garage_b",
        [
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_garage",
                "description": "Blue Ford F150 parked in the garage.",
            }
        ],
    )

    _write_scenario(
        scenarios_dir / "person_garage_a.json",
        "person_garage_a",
        [
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_garage",
                "description": "Person wearing a blue jacket walking in the garage.",
            }
        ],
    )
    _write_scenario(
        scenarios_dir / "person_garage_b.json",
        "person_garage_b",
        [
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_garage",
                "description": "Person wearing a blue jacket walking in the garage.",
            }
        ],
    )

    _write_scenario(
        scenarios_dir / "low_conf_truck_garage_a.json",
        "low_conf_truck_garage_a",
        [
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_garage",
                "description": "Yellow truck parked in the garage.",
            }
        ],
    )
    _write_scenario(
        scenarios_dir / "low_conf_truck_garage_b.json",
        "low_conf_truck_garage_b",
        [
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_garage",
                "description": "Yellow truck parked in the garage.",
            }
        ],
    )

    settings = Settings(
        _env_file=None,
        SKYTRACE_DB_PATH=tmp_path / "defect_api_test.db",
        SKYTRACE_VIDEOS_DIR=tmp_path / "videos",
        SKYTRACE_SIMULATED_DIR=tmp_path / "sim",
        SKYTRACE_ARTIFACTS_DIR=tmp_path / "artifacts",
        SKYTRACE_ZONES_CONFIG=PROJECT_ROOT / "backend" / "config" / "zones.yaml",
        SKYTRACE_RULES_CONFIG=PROJECT_ROOT / "backend" / "config" / "rules.yaml",
        GEMINI_API_KEY="",
    )
    app = create_app(settings, scenarios_dir=scenarios_dir)
    with TestClient(app) as tc:
        yield tc


def test_defect1_normal_daytime_replay_three_times_zero_alerts(api_client: TestClient) -> None:
    for _ in range(3):
        resp = api_client.post("/api/scenarios/01_normal_daytime_patrol/run", json={})
        assert resp.status_code == 200
        body = resp.json()
        assert body["alerts_created_count"] == 0
        assert body["alerts"] == []

    dash = api_client.get("/api/dashboard/summary").json()
    assert "total_alerts" in dash
    assert "total_suppressed_alerts" in dash
    assert dash["total_alerts"] == 0
    assert dash["total_suppressed_alerts"] == 0


def test_defect1_same_scenario_garage_replay_three_times_no_repeat_alert(
    api_client: TestClient,
) -> None:
    run_ids: list[str] = []
    for _ in range(3):
        resp = api_client.post("/api/scenarios/blue_truck_garage_a/run", json={})
        assert resp.status_code == 200
        body = resp.json()
        run_ids.append(body["run"]["run_id"])
        assert body["alerts_created_count"] == 0
        assert body["alerts"] == []

    assert len(set(run_ids)) == 3
    dash = api_client.get("/api/dashboard/summary").json()
    assert "total_alerts" in dash
    assert "total_suppressed_alerts" in dash
    assert dash["total_alerts"] == 0
    assert dash["total_suppressed_alerts"] == 0


def test_defect2_repeat_entry_policy_loading_bay_vs_garage_and_guards(
    api_client: TestClient,
) -> None:
    r1 = api_client.post("/api/scenarios/white_van_loading_a/run", json={"run_id": "van_bay_1"})
    r2 = api_client.post("/api/scenarios/white_van_loading_b/run", json={"run_id": "van_bay_2"})
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["alerts_created_count"] == 0
    assert r2.json()["alerts_created_count"] == 0

    e1 = api_client.post("/api/scenarios/red_suv_entrance_a/run", json={"run_id": "suv_ent_1"})
    e2 = api_client.post("/api/scenarios/red_suv_entrance_b/run", json={"run_id": "suv_ent_2"})
    assert e1.status_code == 200 and e2.status_code == 200
    assert all(a["rule_id"] != "RULE_REPEAT_ENTRY" for a in e2.json()["alerts"])

    g1 = api_client.post("/api/scenarios/blue_truck_garage_a/run", json={"run_id": "trk_gar_1"})
    g2 = api_client.post("/api/scenarios/blue_truck_garage_b/run", json={"run_id": "trk_gar_2"})
    assert g1.status_code == 200 and g2.status_code == 200
    assert g1.json()["alerts_created_count"] == 0
    g2_alerts = g2.json()["alerts"]
    assert any(a["rule_id"] == "RULE_REPEAT_ENTRY" for a in g2_alerts)

    p1 = api_client.post("/api/scenarios/person_garage_a/run", json={"run_id": "per_gar_1"})
    p2 = api_client.post("/api/scenarios/person_garage_b/run", json={"run_id": "per_gar_2"})
    assert p1.status_code == 200 and p2.status_code == 200
    assert all(a["rule_id"] != "RULE_REPEAT_ENTRY" for a in p2.json()["alerts"])

    c1 = api_client.post("/api/scenarios/low_conf_truck_garage_a/run", json={"run_id": "low_gar_1"})
    c2 = api_client.post("/api/scenarios/low_conf_truck_garage_b/run", json={"run_id": "low_gar_2"})
    assert c1.status_code == 200 and c2.status_code == 200
    assert all(a["rule_id"] != "RULE_REPEAT_ENTRY" for a in c2.json()["alerts"])


def test_defect2_zone_garage_empty_polygon_does_not_crash_zone_resolution() -> None:
    zm = ZoneManager.from_yaml(PROJECT_ROOT / "backend" / "config" / "zones.yaml")
    garage = zm.get_zone("zone_garage")
    assert garage is not None
    assert garage.policy.repeat_entry is True
    assert zm.get_zone("zone_entrance").policy.repeat_entry is False  # type: ignore[union-attr]
    assert zm.get_zone("zone_loading_bay").policy.repeat_entry is False  # type: ignore[union-attr]

    vis_obs = UnifiedObservation(
        observation_id="obs_empty_poly_check",
        run_id="run_poly_check",
        frame_id="run_poly_check_f00000",
        timestamp_sec=0.0,
        source_type="visual",
        object_label="truck",
        confidence=0.90,
        confidence_tier="high",
        bbox=NormalizedBBox(x1=0.1, y1=0.7, x2=0.3, y2=0.9),
        description="Visual truck in loading bay with empty garage polygon loaded.",
    )
    resolved = zm.resolve_zone(vis_obs)
    assert resolved.zone_id == "zone_loading_bay"


def test_defect3_analyst_small_talk_zero_tools_via_endpoint(api_client: TestClient) -> None:
    api_client.post("/api/scenarios/blue_truck_garage_a/run", json={"run_id": "talk_run"})
    for phrase in ("hi", "thanks"):
        res = api_client.post(
            "/api/analyst/ask",
            json={"question": phrase, "run_id": "talk_run"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["intent"] == "greeting_or_help"
        assert body["tools_used"] == []
        assert body["tool_calls"] == []
        assert len(body["answer"]) > 0
        assert len(body["answer"]) < 500


def test_defect3_analyst_small_talk_skips_llm_call(repo: EventMemoryRepository) -> None:
    class _ForbiddenLLM(BaseAnalystLLM):
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str) -> str:
            self.calls += 1
            raise AssertionError("LLM should not be called for small-talk intents")

    forbidden = _ForbiddenLLM()
    agent = SecurityAnalystAgent(
        repo,
        llm=forbidden,
        settings=Settings(_env_file=None, GEMINI_API_KEY=""),
    )
    for phrase in ("hi", "thanks"):
        res = agent.ask(phrase)
        assert res.intent == "greeting_or_help"
        assert res.tools_used == []
        assert res.tool_calls == []
    assert forbidden.calls == 0


def test_telemetry_synchronizer_stale_state_and_preserved_missing() -> None:
    samples = [
        TelemetrySample(
            sample_id=1,
            run_id="r_stale",
            timestamp_sec=0.0,
            lat=37.0,
            lon=-122.0,
            alt_m=20.0,
            data_origin="simulated_telemetry",
        ),
        TelemetrySample(
            sample_id=2,
            run_id="r_stale",
            timestamp_sec=2.0,
            lat=37.002,
            lon=-122.002,
            alt_m=22.0,
            data_origin="simulated_telemetry",
        ),
        TelemetrySample(
            sample_id=3,
            run_id="r_stale",
            timestamp_sec=12.0,
            lat=37.01,
            lon=-122.01,
            alt_m=25.0,
            data_origin="simulated_telemetry",
        ),
    ]
    syncer = TelemetrySynchronizer(
        samples,
        exact_match_tolerance_sec=0.25,
        max_sync_delta_sec=1.5,
        stale_tolerance_sec=4.0,
    )

    assert syncer.sync(0.1).telemetry_quality == "matched"
    interp = syncer.sync(1.0)
    assert interp.telemetry_quality == "interpolated"
    assert interp.sync_delta_sec == pytest.approx(1.0)

    stale = syncer.sync(5.0)  # nearest is t=2.0 (delta=3.0s > max_sync_delta 1.5s, <= stale 4.0s)
    assert stale.telemetry_quality == "stale"
    assert stale.nearest_sample_id == 2
    assert stale.sample_timestamp_sec == pytest.approx(2.0)
    assert stale.sync_delta_sec == pytest.approx(3.0)
    assert stale.sample is not None and stale.sample.lat == pytest.approx(37.002)

    missing = syncer.sync(7.0)  # nearest is 5.0s away (> stale_tolerance 4.0s)
    assert missing.telemetry_quality == "missing"
    assert missing.nearest_sample_id is None
    assert missing.sync_delta_sec == pytest.approx(5.0)
    assert missing.sample is None


def test_yaml_scenario_loading_and_api_execution(tmp_path: Path) -> None:
    scenarios_dir = tmp_path / "yaml_scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = scenarios_dir / "sample_yaml_patrol.yaml"
    yaml_path.write_text(
        """scenario_id: sample_yaml_patrol
title: Sample YAML Patrol
category: yaml_loader_test
description: Verifies YAML scenario ingestion alongside JSON.
fps_simulated: 0.5
frames:
  - frame_index: 0
    timestamp_sec: 0.0
    zone_id: zone_garage
    description: Blue Ford F150 parked in the garage.
""",
        encoding="utf-8",
    )
    loaded = load_text_scenario(yaml_path)
    assert loaded.scenario_id == "sample_yaml_patrol"
    assert len(loaded.frames) == 1

    settings = Settings(
        _env_file=None,
        SKYTRACE_DB_PATH=tmp_path / "yaml_api.db",
        SKYTRACE_VIDEOS_DIR=tmp_path / "videos",
        SKYTRACE_SIMULATED_DIR=tmp_path / "sim",
        SKYTRACE_ARTIFACTS_DIR=tmp_path / "artifacts",
        SKYTRACE_ZONES_CONFIG=PROJECT_ROOT / "backend" / "config" / "zones.yaml",
        SKYTRACE_RULES_CONFIG=PROJECT_ROOT / "backend" / "config" / "rules.yaml",
        GEMINI_API_KEY="",
    )
    app = create_app(settings, scenarios_dir=scenarios_dir)
    with TestClient(app) as tc:
        listed = tc.get("/api/scenarios").json()
        assert [s["scenario_name"] for s in listed] == ["sample_yaml_patrol"]
        res = tc.post("/api/scenarios/sample_yaml_patrol/run", json={"run_id": "yaml_run_01"})
        assert res.status_code == 200
        assert res.json()["observations_count"] == 1
