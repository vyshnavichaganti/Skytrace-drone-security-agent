"""Milestone 5 tests: unified perception contract, text perceiver, entity intelligence, and scenarios."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from backend.app.config import PROJECT_ROOT
from backend.app.event_engine.entity_tracker import EntityTracker
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.detector import BaseObjectDetector
from backend.app.perception.pipeline import run_perception_pipeline
from backend.app.perception.text_perceiver import (
    ingest_text_scenario,
    load_text_scenario,
    parse_frame_description,
)
from backend.app.perception.vlm_client import ResilientVLMClient
from backend.app.schemas import Detection, PatrolRun, UnifiedObservation


class _VisualAdapterMockDetector(BaseObjectDetector):
    @property
    def model_name(self) -> str:
        return "mock_yolo_v8n"

    def detect_frame(self, image_bgr: np.ndarray, frame_id: str, run_id: str) -> list[Detection]:
        return [
            Detection(
                detection_id=f"{frame_id}_d0",
                frame_id=frame_id,
                run_id=run_id,
                class_name="truck",
                confidence=0.91,
                confidence_tier="high",
                x1=0.20,
                y1=0.35,
                x2=0.55,
                y2=0.75,
                descriptor=[0.8, 0.1, 0.1, 0.0],
            )
        ]


def test_text_observation_rejects_invented_bbox_or_confidence() -> None:
    with pytest.raises(ValidationError):
        UnifiedObservation(
            observation_id="obs_bad_1",
            run_id="r1",
            frame_id="f1",
            timestamp_sec=0.0,
            source_type="text",
            object_label="truck",
            confidence=0.95,
        )


def test_text_parsing_vehicles_people_and_attributes() -> None:
    obs_truck = parse_frame_description(
        "Frame 1: Blue truck parked near the main entrance.",
        frame_id="run1_f000000",
        run_id="run1",
        timestamp_sec=0.0,
    )
    assert len(obs_truck) == 1
    t = obs_truck[0]
    assert t.source_type == "text"
    assert t.object_label == "truck"
    assert t.color == "blue"
    assert t.zone_id == "zone_entrance"
    assert t.attributes["activity"] == "parked"
    assert t.bbox is None and t.confidence is None

    obs_camry = parse_frame_description(
        "Silver Toyota Camry approaching the loading bay during daytime.",
        frame_id="run1_f000001",
        run_id="run1",
        timestamp_sec=2.0,
    )
    assert len(obs_camry) == 1
    c = obs_camry[0]
    assert c.object_label == "car"
    assert c.color == "silver"
    assert c.vehicle_make_model == "Toyota Camry"
    assert c.zone_id == "zone_loading_bay"
    assert c.attributes["lighting"] == "daytime"

    obs_drone = parse_frame_description(
        "Small black drone hovering over the restricted area.",
        frame_id="run1_f000002",
        run_id="run1",
        timestamp_sec=4.0,
    )
    assert len(obs_drone) == 1
    assert obs_drone[0].object_label == "drone"
    assert obs_drone[0].color == "black"
    assert obs_drone[0].zone_id == "zone_restricted_yard"


def test_text_parsing_multiple_objects_unknown_and_missing_attributes() -> None:
    # Two objects in one sentence; 'red' must stay with person's jacket, not leak to truck
    multi = parse_frame_description(
        "Frame 3: A person wearing a red jacket approaches the truck.",
        frame_id="run1_f000003",
        run_id="run1",
        timestamp_sec=10.0,
    )
    assert [o.object_label for o in multi] == ["person", "truck"]
    person_obs, truck_obs = multi
    assert person_obs.color == "red"
    assert person_obs.attributes.get("clothing") == "red jacket"
    assert truck_obs.color is None
    assert any("not stated" in note.lower() for note in truck_obs.uncertainty_notes)

    # Compound clause with two vehicles
    compound = parse_frame_description(
        "Two cars and a dark motorcycle near the north perimeter.",
        frame_id="run1_f000004",
        run_id="run1",
        timestamp_sec=12.0,
    )
    assert [o.object_label for o in compound] == ["car", "motorcycle"]
    assert compound[0].attributes.get("quantity_hint") == "two"
    assert compound[1].color == "dark"
    assert compound[1].zone_id == "zone_perimeter_north"

    # Unknown object description
    unknown = parse_frame_description(
        "Unidentified object stationary near the fence.",
        frame_id="run1_f000005",
        run_id="run1",
        timestamp_sec=14.0,
    )
    assert len(unknown) == 1
    assert unknown[0].object_label == "unknown"
    assert unknown[0].uncertainty_notes

    # Empty description handled gracefully without crash
    empty = parse_frame_description(
        "   ",
        frame_id="run1_f000006",
        run_id="run1",
        timestamp_sec=16.0,
    )
    assert len(empty) == 1
    assert empty[0].object_label == "unknown"
    assert empty[0].attributes.get("missing_description") is True


def test_visual_and_text_observations_share_contract_and_persistence(
    repo: EventMemoryRepository,
    tmp_path: Path,
) -> None:
    # 1. Visual pipeline produces source_type='visual' UnifiedObservations
    vid_path = tmp_path / "vis.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (320, 240))
    for _ in range(4):
        writer.write(np.full((240, 320, 3), 80, dtype=np.uint8))
    writer.release()

    vis_res = run_perception_pipeline(
        repo=repo,
        run_id="run_vis",
        video_path=vid_path,
        artifacts_dir=tmp_path / "artifacts",
        target_fps=2.0,
        detector=_VisualAdapterMockDetector(),
        vlm_client=ResilientVLMClient(primary=None),
    )
    assert len(vis_res.observations) == 4
    assert all(o.source_type == "visual" and o.bbox is not None and o.confidence is not None for o in vis_res.observations)

    # 2. Text scenario ingestion produces source_type='text' UnifiedObservations in same table
    scenario = load_text_scenario(
        PROJECT_ROOT / "data" / "simulated" / "scenarios" / "03_vehicle_remaining_entrance.json"
    )
    txt_res = ingest_text_scenario(repo, scenario, run_id="run_txt")
    assert txt_res.run.video_origin == "synthetic_scenario"
    assert len(txt_res.frames) == 4
    assert all(f.width is None and f.height is None for f in txt_res.frames)
    assert all(o.source_type == "text" and o.bbox is None and o.confidence is None for o in txt_res.observations)

    # Retrieve from unified repository across both modes
    all_trucks = repo.list_observations(object_label="truck")
    assert {o.source_type for o in all_trucks} == {"visual", "text"}

    # Timestamp, frame_id, and FTS5 retrieval
    by_frame = repo.list_observations(frame_id=txt_res.frames[2].frame_id)
    assert [o.object_label for o in by_frame] == ["person", "truck"]

    by_time = repo.list_observations(run_id="run_txt", start_ts_sec=4.0, end_ts_sec=12.0)
    assert all(4.0 <= o.timestamp_sec <= 12.0 for o in by_time)

    fts_hits = repo.search_observations_fts("red jacket")
    assert len(fts_hits) >= 1
    assert fts_hits[0].object_label == "person"
    person_fts = repo.search_observations_fts("red jacket", object_label="person")
    assert len(person_fts) == 1
    assert person_fts[0].color == "red"


def test_entity_intelligence_matching_visits_uncertainty_and_patrol_isolation(
    repo: EventMemoryRepository,
) -> None:
    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"
    scen_a = load_text_scenario(scenarios_dir / "05_repeated_similar_vehicle.json")
    scen_b = load_text_scenario(scenarios_dir / "05b_repeated_similar_vehicle_followup.json")

    res_a = ingest_text_scenario(repo, scen_a, run_id="patrol_a")
    res_b = ingest_text_scenario(repo, scen_b, run_id="patrol_b")

    tracker = EntityTracker(repo, min_candidate_score=0.50, visit_gap_sec=30.0)
    results_a = tracker.process_observations(res_a.observations)
    results_b = tracker.process_observations(res_b.observations)

    # Patrol A Frame 0 creates unverified_entity; Frame 1 links as candidate_historical_match (visit 1)
    assert results_a[0].appearance.match_kind == "unverified_entity"
    assert results_a[1].appearance.match_kind == "candidate_historical_match"
    assert results_a[1].candidate_matches[0].is_identity_verified is False
    assert results_a[1].entity.visit_count == 1

    # Patrol B observes similar black Ford F-150 -> candidate_historical_match, visit_count becomes 2
    assert results_b[0].appearance.match_kind == "candidate_historical_match"
    assert results_b[0].candidate_matches[0].is_identity_verified is False
    assert results_b[0].candidate_matches[0].identity_confidence < 1.0
    assert results_b[-1].entity.visit_count == 2
    assert results_b[-1].entity.patrol_ids == ["patrol_a", "patrol_b"]
    assert len(results_b[-1].entity.frame_ids) == 4

    # Conflicting color observation must NOT match the black truck
    repo.create_patrol_run(
        PatrolRun(
            run_id="patrol_c",
            video_path="simulated_scenario://color_conflict",
            video_origin="synthetic_scenario",
            telemetry_origin="none",
            fps_source=1.0,
            fps_analyzed=1.0,
            status="completed",
        )
    )
    from backend.app.schemas import Frame

    repo.create_frame(
        Frame(frame_id="patrol_c_f0", run_id="patrol_c", frame_index=0, timestamp_sec=0.0)
    )
    red_truck = parse_frame_description(
        "Red Ford F-150 pickup truck near the entrance.",
        frame_id="patrol_c_f0",
        run_id="patrol_c",
        timestamp_sec=0.0,
    )
    repo.add_observations(red_truck)
    red_res = tracker.process_observation(red_truck[0])
    assert red_res.entity.entity_id != results_b[0].entity.entity_id
    assert red_res.appearance.match_kind == "unverified_entity"

    # Patrol isolation: appearances filtered by run_id only return that patrol
    apps_a = repo.list_entity_appearances(run_id="patrol_a")
    apps_b = repo.list_entity_appearances(run_id="patrol_b")
    assert all(a.run_id == "patrol_a" for a in apps_a)
    assert all(a.run_id == "patrol_b" for a in apps_b)


def test_person_at_same_zone_across_two_patrols_has_no_cross_patrol_visit_history(
    repo: EventMemoryRepository,
) -> None:
    from backend.app.perception.text_perceiver import TextScenario

    # Two separate patrols observing a similarly dressed person at the same zone,
    # with Patrol 1 observing the same person across two timestamps within that single patrol.
    scen_p1 = TextScenario(
        scenario_id="person_privacy_patrol_1",
        title="Person Privacy Patrol 1",
        category="eval",
        frames=[
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_entrance",
                "description": "Person wearing a dark coat standing near the main entrance.",
            },
            {
                "frame_index": 1,
                "timestamp_sec": 12.0,
                "zone_id": "zone_entrance",
                "description": "Person wearing a dark coat pacing near the main entrance.",
            },
        ],
    )
    scen_p2 = TextScenario(
        scenario_id="person_privacy_patrol_2",
        title="Person Privacy Patrol 2",
        category="eval",
        frames=[
            {
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "zone_id": "zone_entrance",
                "description": "Person wearing a dark coat standing near the main entrance.",
            }
        ],
    )
    ing_1 = ingest_text_scenario(repo, scen_p1, run_id="person_patrol_1")
    ing_2 = ingest_text_scenario(repo, scen_p2, run_id="person_patrol_2")

    tracker = EntityTracker(repo, min_candidate_score=0.50, visit_gap_sec=30.0)
    res_1 = tracker.process_observations(ing_1.observations)
    res_2 = tracker.process_observations(ing_2.observations)

    # 1. Within Patrol 1, both observations link to the same single-patrol person entity
    assert res_1[0].entity.entity_id == res_1[1].entity.entity_id
    assert len(res_1[1].entity.frame_ids) == 2
    assert res_1[1].entity.patrol_ids == ["person_patrol_1"]
    assert res_1[1].entity.visit_count == 1

    # 2. Across Patrol 2, person matching is blocked: distinct entity, zero cross-patrol history
    assert res_2[0].entity.entity_id != res_1[0].entity.entity_id
    assert res_2[0].candidate_matches == []
    assert res_2[0].appearance.match_kind == "unverified_entity"
    assert res_2[0].entity.patrol_ids == ["person_patrol_2"]
    assert res_2[0].entity.visit_count == 1
    assert "clothing" not in res_1[0].entity.canonical_attributes
    assert "clothing" not in res_2[0].entity.canonical_attributes
    assert len(repo.list_entity_appearances(entity_id=res_1[0].entity.entity_id)) == 2
    assert len(repo.list_entity_appearances(entity_id=res_2[0].entity.entity_id)) == 1


def test_person_privacy_different_people_same_zone_loitering_and_db_constraints(
    repo: EventMemoryRepository,
    tmp_path: Path,
) -> None:
    from backend.app.alerts.engine import AlertEngine
    from backend.app.event_engine.correlator import TemporalEventCorrelator
    from backend.app.memory.db import DatabaseIntegrityError, db_session
    from backend.app.perception.text_perceiver import TextScenario
    from backend.app.schemas import EntityAppearance, EntityProfile, Frame, NormalizedBBox

    # A. Same person, same patrol -> associated within single patrol for loitering alert
    loiter_scen = TextScenario(
        scenario_id="person_same_patrol_loiter",
        title="Same Person Same Patrol Loitering",
        category="eval",
        frames=[
            {"frame_index": 0, "timestamp_sec": 0.0, "zone_id": "zone_entrance", "description": "Person wearing a dark coat near entrance."},
            {"frame_index": 1, "timestamp_sec": 100.0, "zone_id": "zone_entrance", "description": "Person wearing a dark coat standing near entrance."},
            {"frame_index": 2, "timestamp_sec": 195.0, "zone_id": "zone_entrance", "description": "Person wearing a dark coat remaining near entrance."},
        ],
    )
    ing_loiter = ingest_text_scenario(repo, loiter_scen, run_id="p_loiter_single")
    correlator = TemporalEventCorrelator(repo, alert_engine=AlertEngine(repo))
    corr_loiter = correlator.process_observations(ing_loiter.observations)
    assert any(a.rule_id == "RULE_LOITERING" for a in corr_loiter.alerts_created)
    assert len({eid for res in corr_loiter.entity_results for eid in [res.entity.entity_id]}) == 1
    single_ent = corr_loiter.entity_results[0].entity
    assert single_ent.patrol_ids == ["p_loiter_single"]
    assert "clothing" not in single_ent.canonical_attributes

    # B. Different people in the same zone (same patrol, distinct role/clothing or same frame, and distinct visual tracks)
    diff_scen = TextScenario(
        scenario_id="diff_people_same_zone",
        title="Different People Same Zone",
        category="eval",
        frames=[
            {"frame_index": 0, "timestamp_sec": 0.0, "zone_id": "zone_entrance", "description": "Authorized guard wearing high-visibility vest near entrance."},
            {"frame_index": 1, "timestamp_sec": 20.0, "zone_id": "zone_entrance", "description": "Visitor wearing dark hoodie standing near entrance."},
            {"frame_index": 2, "timestamp_sec": 25.0, "zone_id": "zone_entrance", "description": "Another person walking near entrance."},
        ],
    )
    ing_diff = ingest_text_scenario(repo, diff_scen, run_id="p_diff_people")
    tracker = EntityTracker(repo, min_candidate_score=0.50, visit_gap_sec=30.0)
    res_diff = tracker.process_observations(ing_diff.observations)
    assert len({r.entity.entity_id for r in res_diff}) == 3

    # Distinct visual pedestrian tracker_ids with identical HSV descriptors in the same zone must NOT merge
    repo.create_patrol_run(PatrolRun(run_id="vis_two_people", video_path="two.avi", fps_source=2.0, fps_analyzed=2.0, status="completed"))
    repo.create_frame(Frame(frame_id="vis_tp_f0", run_id="vis_two_people", frame_index=0, timestamp_sec=0.0, width=320, height=240))
    repo.create_frame(Frame(frame_id="vis_tp_f1", run_id="vis_two_people", frame_index=1, timestamp_sec=1.0, width=320, height=240))
    vis_p1 = UnifiedObservation(
        observation_id="obs_tp_1", run_id="vis_two_people", frame_id="vis_tp_f0", timestamp_sec=0.0,
        source_type="visual", object_label="person", zone_id="zone_entrance",
        bbox=NormalizedBBox(x1=0.1, y1=0.2, x2=0.2, y2=0.5), confidence=0.85, confidence_tier="high",
        tracker_id=1, descriptor=[0.9, 0.1, 0.0],
    )
    vis_p2 = UnifiedObservation(
        observation_id="obs_tp_2", run_id="vis_two_people", frame_id="vis_tp_f1", timestamp_sec=1.0,
        source_type="visual", object_label="person", zone_id="zone_entrance",
        bbox=NormalizedBBox(x1=0.6, y1=0.2, x2=0.7, y2=0.5), confidence=0.86, confidence_tier="high",
        tracker_id=2, descriptor=[0.9, 0.1, 0.0],
    )
    repo.add_observations([vis_p1, vis_p2])
    r_p1 = tracker.process_observation(vis_p1)
    r_p2 = tracker.process_observation(vis_p2)
    assert r_p1.entity.entity_id != r_p2.entity.entity_id

    # C. DB / Schema constraints block cross-patrol person linking at Pydantic, Repository, and SQLite Trigger layers
    with pytest.raises(ValueError, match="Privacy constraint violation"):
        EntityProfile(
            entity_id="ent_person_bad",
            object_label="person",
            first_seen_ts_sec=0.0,
            last_seen_ts_sec=10.0,
            patrol_ids=["p1", "p2"],
            frame_ids=["f1", "f2"],
        )

    # SQLite trigger rejects direct SQL cross-patrol person update & appearance insertion
    person_id = r_p1.entity.entity_id
    with pytest.raises(DatabaseIntegrityError, match="Privacy constraint violation"):
        with db_session(repo.db_path) as conn:
            conn.execute(
                'UPDATE entities SET patrol_ids_json = ? WHERE entity_id = ?',
                ('["vis_two_people", "p_diff_people"]', person_id),
            )

    with pytest.raises(ValueError, match="Privacy constraint violation"):
        repo.add_entity_appearance(
            EntityAppearance(
                appearance_id="app_bad_cross",
                entity_id=person_id,
                observation_id=ing_diff.observations[0].observation_id,
                run_id="p_diff_people",
                frame_id=ing_diff.frames[0].frame_id,
                timestamp_sec=0.0,
                match_kind="candidate_historical_match",
                identity_confidence=0.6,
                explanation="Forbidden cross-patrol link",
            )
        )


def test_vehicle_cross_patrol_candidate_matching_unverified_and_requires_departure(
    repo: EventMemoryRepository,
) -> None:
    from backend.app.alerts.engine import AlertEngine
    from backend.app.event_engine.correlator import TemporalEventCorrelator
    from backend.app.perception.text_perceiver import TextScenario

    correlator = TemporalEventCorrelator(repo, alert_engine=AlertEngine(repo))

    # 1. Similar vehicles across two patrols retain unverified candidate matching (never confirmed physical identity)
    v_patrol_1 = TextScenario(
        scenario_id="veh_p1",
        title="Blue F150 Loading Bay Morning",
        category="eval",
        frames=[
            {"frame_index": 0, "timestamp_sec": 0.0, "zone_id": "zone_loading_bay", "description": "Blue Ford F-150 pickup truck stopped at loading bay."},
            {"frame_index": 1, "timestamp_sec": 120.0, "zone_id": "zone_loading_bay", "description": "Blue Ford F-150 pickup truck leaving the loading bay."},
        ],
    )
    v_patrol_2 = TextScenario(
        scenario_id="veh_p2",
        title="Similar Blue F150 Garage Noon",
        category="eval",
        frames=[
            {"frame_index": 0, "timestamp_sec": 0.0, "zone_id": "zone_garage", "description": "Blue Ford F-150 pickup truck parked in garage."},
        ],
    )
    ing_v1 = ingest_text_scenario(repo, v_patrol_1, run_id="veh_run_1")
    ing_v2 = ingest_text_scenario(repo, v_patrol_2, run_id="veh_run_2")
    res_v1 = correlator.process_observations(ing_v1.observations)
    res_v2 = correlator.process_observations(ing_v2.observations)

    assert res_v2.entity_results[0].appearance.match_kind == "candidate_historical_match"
    assert res_v2.entity_results[0].candidate_matches[0].is_identity_verified is False
    assert res_v2.entity_results[0].candidate_matches[0].identity_confidence < 1.0
    assert res_v2.entity_results[0].entity.identity_status != "confirmed_track_identity"
    assert res_v2.entity_results[0].entity.visit_count == 2
    assert any(a.rule_id == "RULE_REPEAT_ENTRY" for a in res_v2.alerts_created)

    # 2. Within a single patrol, repeat observations WITHOUT departure must NOT fire RULE_REPEAT_ENTRY
    no_dep_scen = TextScenario(
        scenario_id="veh_no_departure",
        title="Stationary Silver Sedan in Garage",
        category="eval",
        frames=[
            {"frame_index": 0, "timestamp_sec": 0.0, "zone_id": "zone_garage", "description": "Silver Toyota Camry parked in the garage."},
            {"frame_index": 1, "timestamp_sec": 75.0, "zone_id": "zone_garage", "description": "Silver Toyota Camry parked in the garage."},
        ],
    )
    ing_nd = ingest_text_scenario(repo, no_dep_scen, run_id="veh_run_nodep")
    res_nd = correlator.process_observations(ing_nd.observations)
    assert res_nd.entity_results[-1].entity.visit_count == 1
    assert all(a.rule_id != "RULE_REPEAT_ENTRY" for a in res_nd.alerts_created)


def test_visual_confirmed_track_identity_scoped_to_single_patrol(
    repo: EventMemoryRepository,
) -> None:
    from backend.app.schemas import Frame, NormalizedBBox

    for run_id in ("vis_run_1", "vis_run_2"):
        repo.create_patrol_run(
            PatrolRun(
                run_id=run_id,
                video_path=f"{run_id}.avi",
                fps_source=2.0,
                fps_analyzed=2.0,
                status="completed",
            )
        )
        for idx in range(2):
            repo.create_frame(
                Frame(
                    frame_id=f"{run_id}_f{idx}",
                    run_id=run_id,
                    frame_index=idx,
                    timestamp_sec=float(idx),
                    width=320,
                    height=240,
                )
            )

    obs_r1 = [
        UnifiedObservation(
            observation_id=f"obs_r1_{i}",
            run_id="vis_run_1",
            frame_id=f"vis_run_1_f{i}",
            timestamp_sec=float(i),
            source_type="visual",
            object_label="car",
            bbox=NormalizedBBox(x1=0.1, y1=0.2, x2=0.4, y2=0.5),
            confidence=0.88,
            confidence_tier="high",
            tracker_id=1,
            descriptor=[0.9, 0.1, 0.0],
        )
        for i in range(2)
    ]
    obs_r2 = [
        UnifiedObservation(
            observation_id="obs_r2_0",
            run_id="vis_run_2",
            frame_id="vis_run_2_f0",
            timestamp_sec=0.0,
            source_type="visual",
            object_label="car",
            bbox=NormalizedBBox(x1=0.1, y1=0.2, x2=0.4, y2=0.5),
            confidence=0.87,
            confidence_tier="high",
            tracker_id=1,  # Same integer tracker_id in a different patrol run!
            descriptor=[0.9, 0.1, 0.0],
        )
    ]
    repo.add_observations(obs_r1 + obs_r2)

    tracker = EntityTracker(repo)
    res_r1 = tracker.process_observations(obs_r1)
    res_r2 = tracker.process_observations(obs_r2)

    # Within vis_run_1: continuous tracker_id=1 -> confirmed_track_identity
    assert res_r1[1].appearance.match_kind == "confirmed_track_identity"
    assert res_r1[1].entity.entity_id == res_r1[0].entity.entity_id

    # Across vis_run_2 with same tracker_id=1: must NEVER be confirmed_track_identity!
    assert res_r2[0].appearance.match_kind == "candidate_historical_match"
    assert res_r2[0].entity.visit_count == 2


def test_all_simulated_scenarios_load_and_ingest_cleanly(
    repo: EventMemoryRepository,
) -> None:
    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"
    files = sorted(scenarios_dir.glob("*.json"))
    assert len(files) >= 8

    tracker = EntityTracker(repo)
    for path in files:
        scenario = load_text_scenario(path)
        ingest_res = ingest_text_scenario(repo, scenario)
        assert ingest_res.run.status == "completed"
        assert len(ingest_res.frames) == len(scenario.frames)
        assert len(ingest_res.observations) >= len(scenario.frames)
        resolutions = tracker.process_observations(ingest_res.observations)
        assert len(resolutions) == len(ingest_res.observations)
