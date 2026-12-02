"""Milestone 6 tests: zones, temporal correlation, deterministic rules, cooldowns, and Event DNA."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app.alerts.engine import AlertEngine, RulesRegistry, is_within_after_hours
from backend.app.config import PROJECT_ROOT
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.event_engine.zone_manager import ZoneManager
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.detector import BaseObjectDetector
from backend.app.perception.pipeline import run_perception_pipeline
from backend.app.perception.text_perceiver import ingest_text_scenario, load_text_scenario
from backend.app.perception.vlm_client import ResilientVLMClient
from backend.app.schemas import Detection, Frame, NormalizedBBox, PatrolRun, UnifiedObservation


class _VisualZoneMockDetector(BaseObjectDetector):
    """Emits a person inside zone_restricted_yard [x=0..0.45, y=0..0.65] across frames."""

    def __init__(self, *, conf: float = 0.89, moving: bool = False) -> None:
        self._step = 0
        self._conf = conf
        self._moving = moving

    @property
    def model_name(self) -> str:
        return "mock_yolo_v8n"

    def detect_frame(self, image_bgr: np.ndarray, frame_id: str, run_id: str) -> list[Detection]:
        i = self._step
        self._step += 1
        x1 = 0.10 + (0.20 * i if self._moving else 0.01 * i)
        x2 = min(0.95, x1 + 0.12)
        return [
            Detection(
                detection_id=f"{frame_id}_d0",
                frame_id=frame_id,
                run_id=run_id,
                class_name="person",
                confidence=self._conf,
                confidence_tier="high" if self._conf >= 0.45 else "low_confidence_candidate",
                x1=round(x1, 4),
                y1=0.20,
                x2=round(x2, 4),
                y2=0.50,
                descriptor=[0.3, 0.5, 0.2],
            )
        ]


def test_zone_manager_yaml_polygons_text_and_missing_location() -> None:
    zm = ZoneManager.from_yaml(PROJECT_ROOT / "backend" / "config" / "zones.yaml")
    assert zm.get_zone("zone_restricted_yard") is not None

    # Visual bbox bottom-center inside restricted yard [0..0.45, 0..0.65] -> (0.20, 0.50)
    vis_obs = UnifiedObservation(
        observation_id="o_vis_1",
        run_id="r1",
        frame_id="f1",
        timestamp_sec=0.0,
        source_type="visual",
        object_label="person",
        bbox=NormalizedBBox(x1=0.15, y1=0.20, x2=0.25, y2=0.50),
        confidence=0.90,
    )
    z_vis = zm.resolve_zone(vis_obs)
    assert z_vis.zone_id == "zone_restricted_yard"
    assert z_vis.restriction_level == "restricted"
    assert z_vis.location_certainty == "geometric"

    # Text without zone never invents a location
    txt_no_zone = UnifiedObservation(
        observation_id="o_txt_1",
        run_id="r1",
        frame_id="f1",
        timestamp_sec=0.0,
        source_type="text",
        object_label="car",
        description="Vehicle passing briefly.",
    )
    z_missing = zm.resolve_zone(txt_no_zone)
    assert z_missing.zone_id == "zone_unassigned"
    assert z_missing.location_certainty == "missing"
    assert z_missing.restriction_level == "public"


def test_after_hours_midnight_crossing_logic() -> None:
    for hour, minute, expected in [
        (21, 59, False),
        (22, 0, True),
        (23, 45, True),
        (0, 0, True),
        (3, 30, True),
        (5, 59, True),
        (6, 0, False),
        (14, 15, False),
    ]:
        dt = datetime(2026, 12, 1, hour, minute, 0, tzinfo=timezone.utc)
        assert is_within_after_hours(dt, "22:00", "06:00") is expected


def test_normal_daytime_patrol_produces_zero_false_alerts(repo: EventMemoryRepository) -> None:
    scen = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "01_normal_daytime_patrol.json"
    )
    ingest = ingest_text_scenario(repo, scen, run_id="run_daytime")
    correlator = TemporalEventCorrelator(repo)
    res = correlator.process_observations(ingest.observations)

    assert len(res.events) == 3
    assert res.alerts_created == []
    assert repo.list_alerts(run_id="run_daytime") == []


def test_restricted_zone_entry_and_missing_telemetry_conservative_handling(
    repo: EventMemoryRepository,
) -> None:
    scen = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "04_person_approaching_restricted.json"
    )
    ingest = ingest_text_scenario(repo, scen, run_id="run_restricted")
    correlator = TemporalEventCorrelator(repo)
    res = correlator.process_observations(ingest.observations)

    # All 3 observations of the same person in zone_restricted_yard correlate into 1 person Event
    person_events = [e for e in res.events if e.primary_class == "person"]
    assert len(person_events) == 1
    evt = person_events[0]
    assert evt.zone_id == "zone_restricted_yard"
    assert evt.duration_sec == pytest.approx(12.0)
    assert "missing_telemetry" in evt.degradation_flags
    assert evt.dna.telemetry.telemetry_quality == "missing"
    assert evt.dna.telemetry.lat is None and evt.dna.telemetry.lon is None
    assert len(evt.dna.related_observation_ids) == 3
    assert len(evt.dna.source_frame_ids) == 3

    # Only 1 RULE_RESTRICTED_ZONE_ENTRY alert created; subsequent frames suppressed (not spammed)
    assert len(res.alerts_created) == 1
    alert = res.alerts_created[0]
    assert alert.rule_id == "RULE_RESTRICTED_ZONE_ENTRY"
    assert alert.severity == "high"
    assert len(res.suppressed_alert_ids) == 2

    db_alert = repo.get_alert(alert.alert_id)
    assert db_alert is not None
    assert db_alert.suppressed_count == 2
    assert set(db_alert.rule_trace["observation_ids"]) == set(evt.dna.related_observation_ids)
    assert set(db_alert.rule_trace["frame_ids"]) == set(evt.dna.source_frame_ids)

    # Every referenced observation and frame resolves in SQLite
    for oid in evt.dna.related_observation_ids:
        assert repo.get_observation(oid) is not None
    for fid in evt.dna.source_frame_ids:
        assert repo.get_frame(fid) is not None


def test_loitering_duration_and_cooldown_deduplication(repo: EventMemoryRepository) -> None:
    # 1. Extended loitering scenario (0s..220s >= 180s) triggers RULE_LOITERING once and suppresses repeat frame
    scen_long = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "09_vehicle_loitering_entrance.json"
    )
    ingest_long = ingest_text_scenario(repo, scen_long, run_id="run_loiter_long")
    correlator = TemporalEventCorrelator(repo)
    res_long = correlator.process_observations(ingest_long.observations)

    assert len(res_long.events) == 1
    evt = res_long.events[0]
    assert evt.duration_sec == pytest.approx(220.0)
    assert len(evt.dna.related_observation_ids) == 5
    loiter_alerts = [a for a in res_long.alerts_created if a.rule_id == "RULE_LOITERING"]
    assert len(loiter_alerts) == 1
    assert repo.get_alert(loiter_alerts[0].alert_id).suppressed_count == 1  # type: ignore[union-attr]
    assert evt.dna.rule_evaluation.rule_id == "RULE_LOITERING"

    # 2. Short entrance stay (20s < 180s) does NOT trigger RULE_LOITERING
    scen_short = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "03_vehicle_remaining_entrance.json"
    )
    ingest_short = ingest_text_scenario(repo, scen_short, run_id="run_loiter_short")
    res_short = correlator.process_observations(ingest_short.observations)
    assert all(a.rule_id != "RULE_LOITERING" for a in res_short.alerts_created)


def test_after_hours_rule_wall_clock_and_missing_time_guard(repo: EventMemoryRepository) -> None:
    # 1. Explicit nighttime scenario triggers RULE_AFTER_HOURS_ACTIVITY
    scen_night = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "06_nighttime_activity.json"
    )
    ingest_night = ingest_text_scenario(repo, scen_night, run_id="run_night")
    correlator = TemporalEventCorrelator(repo)
    res_night = correlator.process_observations(ingest_night.observations)
    after_alerts = [a for a in res_night.alerts_created if a.rule_id == "RULE_AFTER_HOURS_ACTIVITY"]
    assert len(after_alerts) >= 1

    # 2. Missing wall-clock & no lighting mention must NOT trigger RULE_AFTER_HOURS_ACTIVITY
    repo.create_patrol_run(
        PatrolRun(
            run_id="run_no_clock",
            video_path="sim://no_clock",
            video_origin="synthetic_scenario",
            telemetry_origin="none",
            fps_source=1.0,
            fps_analyzed=1.0,
            status="completed",
        )
    )
    repo.create_frame(
        Frame(frame_id="run_no_clock_f0", run_id="run_no_clock", frame_index=0, timestamp_sec=0.0)
    )
    obs_no_clock = UnifiedObservation(
        observation_id="obs_no_clock_0",
        run_id="run_no_clock",
        frame_id="run_no_clock_f0",
        timestamp_sec=0.0,
        source_type="text",
        object_label="car",
        zone_id="zone_entrance",
        description="Car passing main entrance.",
    )
    repo.add_observations([obs_no_clock])
    step = correlator.process_observation(obs_no_clock)
    assert step.alert_outcome.alerts_created == []
    ah_eval = next(e for e in step.alert_outcome.evaluations if e.rule_id == "RULE_AFTER_HOURS_ACTIVITY")
    assert ah_eval.triggered is False
    assert "missing" in ah_eval.reason.lower()

    # 3. Confirmed 23:30 UTC wall clock triggers RULE_AFTER_HOURS_ACTIVITY even without text lighting word
    repo.create_patrol_run(
        PatrolRun(
            run_id="run_2330",
            video_path="sim://2330",
            video_origin="synthetic_scenario",
            telemetry_origin="none",
            fps_source=1.0,
            fps_analyzed=1.0,
            status="completed",
        )
    )
    repo.create_frame(
        Frame(
            frame_id="run_2330_f0",
            run_id="run_2330",
            frame_index=0,
            timestamp_sec=0.0,
            wall_ts_utc=datetime(2026, 12, 1, 23, 30, 0, tzinfo=timezone.utc),
        )
    )
    obs_2330 = UnifiedObservation(
        observation_id="obs_2330_0",
        run_id="run_2330",
        frame_id="run_2330_f0",
        timestamp_sec=0.0,
        source_type="text",
        object_label="person",
        zone_id="zone_entrance",
        description="Person walking near main entrance.",
    )
    repo.add_observations([obs_2330])
    step_2330 = correlator.process_observation(obs_2330)
    assert any(a.rule_id == "RULE_AFTER_HOURS_ACTIVITY" for a in step_2330.alert_outcome.alerts_created)


def test_repeat_entry_across_patrols_and_patrol_isolation(repo: EventMemoryRepository) -> None:
    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"
    scen_a = load_text_scenario(scenarios_dir / "05_repeated_similar_vehicle.json")
    scen_b = load_text_scenario(scenarios_dir / "05b_repeated_similar_vehicle_followup.json")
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

    ing_a = ingest_text_scenario(repo, scen_a, run_id="patrol_rep_a")
    ing_ent = ingest_text_scenario(repo, scen_b, run_id="patrol_rep_ent")
    ing_gar = ingest_text_scenario(repo, scen_garage, run_id="patrol_rep_b")

    correlator = TemporalEventCorrelator(repo)
    res_a = correlator.process_observations(ing_a.observations)
    res_ent = correlator.process_observations(ing_ent.observations)
    res_b = correlator.process_observations(ing_gar.observations)

    # Patrol A (zone_loading_bay, repeat_entry=false): 1 distinct visit -> no repeat alert
    assert all(a.rule_id != "RULE_REPEAT_ENTRY" for a in res_a.alerts_created)
    # Entrance patrol (zone_entrance, repeat_entry=false): excluded by zone policy -> no repeat alert
    assert all(a.rule_id != "RULE_REPEAT_ENTRY" for a in res_ent.alerts_created)
    # Patrol B (zone_garage, repeat_entry=true): RULE_REPEAT_ENTRY fires with unverified identity caveat
    rep_alerts = [a for a in res_b.alerts_created if a.rule_id == "RULE_REPEAT_ENTRY"]
    assert len(rep_alerts) == 1
    assert rep_alerts[0].rule_trace["observed"]["visit_count"] >= 2
    assert rep_alerts[0].rule_trace["observed"]["is_identity_verified"] is False

    # Patrol isolation: separate events per patrol run
    assert {e.run_id for e in res_a.events} == {"patrol_rep_a"}
    assert {e.run_id for e in res_b.events} == {"patrol_rep_b"}
    assert res_a.events[0].event_id != res_b.events[0].event_id
    assert len(res_b.events[0].dna.candidate_matches) >= 1


def test_unknown_and_incomplete_scenarios_no_false_certainty(repo: EventMemoryRepository) -> None:
    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"
    for fname, rid in [
        ("07_unknown_object_observation.json", "run_unk"),
        ("08_incomplete_frame_info.json", "run_inc"),
    ]:
        scen = load_text_scenario(scenarios_dir / fname)
        ing = ingest_text_scenario(repo, scen, run_id=rid)
        correlator = TemporalEventCorrelator(repo)
        res = correlator.process_observations(ing.observations)
        assert len(res.events) >= 1
        # Unknown objects and unassigned locations must NOT trigger restricted/loiter/repeat alerts
        assert res.alerts_created == []
        assert any(e.evidence_quality == "degraded" for e in res.events)


def test_visual_pipeline_feeds_event_correlator_and_respects_low_confidence_guard(
    repo: EventMemoryRepository,
    tmp_path: Path,
) -> None:
    vid_path = tmp_path / "vis_restricted.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (320, 240))
    for _ in range(4):
        writer.write(np.full((240, 320, 3), 50, dtype=np.uint8))
    writer.release()

    # 1. High-confidence visual detections inside restricted zone polygon -> triggers RULE_RESTRICTED_ZONE_ENTRY
    vis_high = run_perception_pipeline(
        repo=repo,
        run_id="vis_high_run",
        video_path=vid_path,
        artifacts_dir=tmp_path / "artifacts",
        target_fps=2.0,
        detector=_VisualZoneMockDetector(conf=0.89),
        vlm_client=ResilientVLMClient(primary=None),
    )
    correlator = TemporalEventCorrelator(repo)
    high_res = correlator.process_observations(vis_high.observations)
    assert len(high_res.events) == 1
    assert high_res.events[0].zone_id == "zone_restricted_yard"
    assert len(high_res.alerts_created) == 1
    assert high_res.alerts_created[0].rule_id == "RULE_RESTRICTED_ZONE_ENTRY"

    # 2. Low-confidence visual detections only -> logged in EventDNA, does NOT trigger restricted entry alert
    vis_low = run_perception_pipeline(
        repo=repo,
        run_id="vis_low_run",
        video_path=vid_path,
        artifacts_dir=tmp_path / "artifacts",
        target_fps=2.0,
        detector=_VisualZoneMockDetector(conf=0.33),
        vlm_client=ResilientVLMClient(primary=None),
    )
    low_res = correlator.process_observations(vis_low.observations)
    assert len(low_res.events) == 1
    assert "low_confidence_detections_only" in low_res.events[0].degradation_flags
    assert low_res.alerts_created == []
