"""Milestone 2 tests: config, Pydantic schemas, SQLite WAL/FK/FTS5, and Event DNA repository."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.app.config import PROJECT_ROOT, Settings
from backend.app.memory.db import (
    DatabaseIntegrityError,
    RecordNotFoundError,
    get_connection,
    init_db,
)
from backend.app.memory.repository import EventMemoryRepository
from backend.app.schemas import (
    Alert,
    ConfidenceAndQuality,
    DataOriginInfo,
    Detection,
    DetectionSummary,
    EventDNA,
    EventReview,
    Frame,
    KeyframeRef,
    ObjectTrack,
    PatrolRun,
    RuleEvaluation,
    SecurityEvent,
    TelemetrySample,
    TelemetrySummary,
    TemporalWindow,
    TrackingSummary,
    VLMContext,
    VisualSimilarityCandidate,
    ZoneInfo,
)


def _sample_event(
    event_id: str = "evt_001",
    run_id: str = "run_001",
    zone_id: str = "zone_restricted_yard",
    frame_ids: list[str] | None = None,
    summary_text: str = "Person loitering near fenced server yard.",
    vlm_summary: str = "Individual wearing dark jacket standing near perimeter gate.",
    rule_id: str = "RULE_LOITERING",
) -> SecurityEvent:
    frames = frame_ids if frame_ids is not None else ["run_001_f000010", "run_001_f000011"]
    t0 = datetime(2026, 12, 1, 8, 45, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=18.5)
    dna = EventDNA(
        event_id=event_id,
        run_id=run_id,
        data_origin=DataOriginInfo(
            video_source="observed_video",
            telemetry_source="simulated_telemetry",
        ),
        temporal=TemporalWindow(
            start_ts_sec=10.0,
            end_ts_sec=28.5,
            duration_sec=18.5,
            start_utc=t0,
            end_utc=t1,
        ),
        source_frame_ids=frames,
        keyframes=[
            KeyframeRef(
                frame_id=frames[0],
                role="peak_confidence",
                image_path=f"data/artifacts/{frames[0]}.jpg",
            )
        ]
        if frames
        else [],
        detections=DetectionSummary(
            primary_class="person",
            observation_count=12,
            high_conf_count=11,
            low_conf_count=1,
            mean_confidence=0.84,
            max_confidence=0.93,
            model="yolov8n.pt",
        ),
        tracking=TrackingSummary(
            tracker_id=7,
            track_continuity_score=0.92,
            track_gaps=1,
            visual_similarity_candidates=[
                VisualSimilarityCandidate(
                    candidate_event_id="evt_prev_001",
                    candidate_tracker_id=3,
                    similarity_score=0.77,
                )
            ],
        ),
        telemetry=TelemetrySummary(
            telemetry_quality="matched",
            sample_ids=[1],
            mean_altitude_m=24.5,
            lat=37.4219,
            lon=-122.0840,
            heading_deg=140.0,
            drone_speed_mps=0.5,
        ),
        zone=ZoneInfo(
            zone_id=zone_id,
            zone_label="Restricted Server Yard",
            restriction_level="restricted",
            coordinate_frame="image_normalized",
        ),
        vlm_context=VLMContext(
            status="ok",
            provider="gemini-2.5-flash",
            scene_summary=vlm_summary,
            observed_activity="standing near gate",
            salient_attributes=["dark_jacket", "near_fence"],
        ),
        rule_evaluation=RuleEvaluation(
            triggered=True,
            rule_id=rule_id,
            thresholds={"min_dwell_sec": 15.0},
            observed={"dwell_sec": 18.5},
            reason="Dwell time 18.5s >= 15.0s inside restricted zone.",
        ),
        confidence_and_quality=ConfidenceAndQuality(
            overall_confidence=0.87,
            evidence_quality="high",
            degradation_flags=[],
        ),
    )
    return SecurityEvent(
        event_id=event_id,
        run_id=run_id,
        tracker_id=7,
        primary_class="person",
        zone_id=zone_id,
        start_ts_sec=10.0,
        end_ts_sec=28.5,
        duration_sec=18.5,
        confidence=0.87,
        evidence_quality="high",
        degradation_flags=[],
        review_status="unreviewed",
        summary_text=summary_text,
        dna=dna,
    )


def test_settings_env_loading_and_windows_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_db = tmp_path / "custom" / "sky.db"
    monkeypatch.setenv("SKYTRACE_DB_PATH", str(custom_db))
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.setenv("SKYTRACE_TARGET_FPS", "4.0")

    settings = Settings(_env_file=None)
    assert settings.db_path == custom_db
    assert settings.gemini_api_key is None
    assert settings.has_gemini_key is False
    assert settings.target_fps == 4.0
    assert settings.videos_dir == (PROJECT_ROOT / "data/videos").resolve()


def test_pydantic_validation_rules() -> None:
    # Invalid bbox (x2 <= x1)
    with pytest.raises(ValidationError):
        Detection(
            detection_id="det_bad",
            frame_id="f1",
            run_id="r1",
            class_name="person",
            confidence=0.8,
            x1=0.6,
            y1=0.2,
            x2=0.4,
            y2=0.9,
        )

    # Invalid confidence (> 1.0)
    with pytest.raises(ValidationError):
        Detection(
            detection_id="det_bad_conf",
            frame_id="f1",
            run_id="r1",
            class_name="person",
            confidence=1.2,
            x1=0.1,
            y1=0.2,
            x2=0.4,
            y2=0.9,
        )

    # Invalid track timestamps (last < first)
    with pytest.raises(ValidationError):
        ObjectTrack(
            run_id="r1",
            tracker_id=1,
            class_name="car",
            first_ts_sec=12.0,
            last_ts_sec=8.0,
            frame_count=5,
            continuity_score=0.9,
        )

    # Visual similarity candidate MUST never claim verified physical identity
    with pytest.raises(ValidationError):
        VisualSimilarityCandidate(
            candidate_event_id="evt_other",
            similarity_score=0.95,
            is_identity_verified=True,  # type: ignore[arg-type]
        )

    # SecurityEvent mismatched DNA event_id rejected
    evt = _sample_event()
    bad_dna = evt.dna.model_copy(update={"event_id": "evt_mismatch"})
    with pytest.raises(ValidationError):
        SecurityEvent(**{**evt.model_dump(), "dna": bad_dna})


def test_sqlite_wal_foreign_keys_and_schema_initialized(temp_db_path: Path) -> None:
    init_db(temp_db_path)
    conn = get_connection(temp_db_path)
    try:
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert fk_enabled == 1
        assert str(journal_mode).lower() == "wal"

        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        expected = {
            "patrol_runs",
            "telemetry_samples",
            "frames",
            "detections",
            "tracks",
            "vlm_analyses",
            "events",
            "event_frames",
            "alerts",
            "event_reviews",
            "events_fts",
        }
        assert expected.issubset(tables)
    finally:
        conn.close()


def test_foreign_key_constraints_enforced(repo: EventMemoryRepository) -> None:
    # Frame without parent PatrolRun fails
    with pytest.raises(DatabaseIntegrityError):
        repo.create_frame(
            Frame(
                frame_id="missing_run_f1",
                run_id="nonexistent_run",
                frame_index=0,
                timestamp_sec=0.0,
                width=1280,
                height=720,
            )
        )

    # Event without parent PatrolRun fails
    with pytest.raises(DatabaseIntegrityError):
        repo.create_event(_sample_event(run_id="nonexistent_run", frame_ids=[]))

    # Review for non-existent Event fails
    with pytest.raises(RecordNotFoundError):
        repo.add_event_review(
            EventReview(
                review_id="rev_missing",
                event_id="evt_missing",
                new_status="confirmed",
                reviewer="analyst_1",
                notes="Cannot review missing event.",
            )
        )


def test_full_event_dna_roundtrip_and_relationships(repo: EventMemoryRepository) -> None:
    run = repo.create_patrol_run(
        PatrolRun(
            run_id="run_001",
            video_path="data/videos/patrol_01.mp4",
            video_origin="observed_video",
            telemetry_origin="simulated_telemetry",
            fps_source=30.0,
            fps_analyzed=2.0,
            status="running",
        )
    )
    assert repo.get_patrol_run(run.run_id) is not None

    samples = repo.add_telemetry_samples(
        [
            TelemetrySample(
                run_id="run_001",
                timestamp_sec=10.0,
                lat=37.4219,
                lon=-122.0840,
                local_x_m=12.0,
                local_y_m=8.0,
                alt_m=24.5,
                heading_deg=140.0,
                speed_mps=0.5,
                battery_pct=88.0,
                camera_zone_hint="zone_restricted_yard",
                data_origin="simulated_telemetry",
            )
        ]
    )
    assert samples[0].sample_id is not None

    f1 = repo.create_frame(
        Frame(
            frame_id="run_001_f000010",
            run_id="run_001",
            frame_index=10,
            timestamp_sec=10.0,
            telemetry_sample_id=samples[0].sample_id,
            telemetry_quality="matched",
            keyframe_path="data/artifacts/run_001_f000010.jpg",
            width=1920,
            height=1080,
        )
    )
    f2 = repo.create_frame(
        Frame(
            frame_id="run_001_f000011",
            run_id="run_001",
            frame_index=11,
            timestamp_sec=10.5,
            telemetry_sample_id=samples[0].sample_id,
            telemetry_quality="interpolated",
            width=1920,
            height=1080,
        )
    )

    repo.add_detections(
        [
            Detection(
                detection_id="det_001",
                frame_id=f1.frame_id,
                run_id="run_001",
                tracker_id=7,
                class_name="person",
                confidence=0.91,
                confidence_tier="high",
                x1=0.35,
                y1=0.40,
                x2=0.45,
                y2=0.72,
                zone_id="zone_restricted_yard",
                descriptor=[0.1, 0.2, 0.7],
            )
        ]
    )
    assert len(repo.list_detections_for_frame(f1.frame_id)) == 1

    track = repo.upsert_track(
        ObjectTrack(
            run_id="run_001",
            tracker_id=7,
            class_name="person",
            first_ts_sec=10.0,
            last_ts_sec=28.5,
            frame_count=12,
            gap_count=1,
            continuity_score=0.92,
        )
    )
    assert track.identity_scope == "intra_clip_tracker"
    assert len(repo.list_tracks_for_run("run_001")) == 1

    event = repo.create_event(_sample_event(frame_ids=[f1.frame_id, f2.frame_id]))
    assert repo.list_event_frame_ids(event.event_id) == [f1.frame_id, f2.frame_id]

    alert = repo.create_alert(
        Alert(
            alert_id="alt_001",
            event_id=event.event_id,
            run_id="run_001",
            rule_id="RULE_LOITERING",
            severity="high",
            status="active",
            suppressed_count=0,
            cooldown_until_ts=88.5,
            rule_trace={"dwell_sec": 18.5, "threshold_sec": 15.0},
        )
    )
    updated_alert = repo.increment_alert_suppression(alert.alert_id, new_cooldown_until_ts=95.0)
    assert updated_alert.suppressed_count == 1
    assert updated_alert.cooldown_until_ts == 95.0

    # Sequential human-in-the-loop reviews preserve append-only audit trail
    rev1 = repo.add_event_review(
        EventReview(
            review_id="rev_001",
            event_id=event.event_id,
            previous_status="confirmed",  # deliberately wrong caller input; DB overrides cleanly
            new_status="needs_context",
            reviewer="op_alice",
            notes="Checking maintenance schedule for server yard.",
        )
    )
    assert rev1.previous_status == "unreviewed"

    rev2 = repo.add_event_review(
        EventReview(
            review_id="rev_002",
            event_id=event.event_id,
            new_status="confirmed",
            reviewer="op_bob",
            notes="Unauthorized entry confirmed by perimeter badge log.",
        )
    )
    assert rev2.previous_status == "needs_context"

    loaded_dna = repo.get_event_dna(event.event_id)
    assert loaded_dna is not None
    assert loaded_dna.data_origin.telemetry_source == "simulated_telemetry"
    assert len(loaded_dna.alert_history) == 1
    assert loaded_dna.alert_history[0].suppressed_duplicates == 1
    assert loaded_dna.review_status.current_status == "confirmed"
    assert [r.new_status for r in loaded_dna.review_status.history] == [
        "needs_context",
        "confirmed",
    ]

    completed_run = repo.update_patrol_run(
        "run_001",
        status="completed",
        completed_at=datetime.now(timezone.utc),
        pipeline_metrics={"frames_processed": 2, "alerts_created": 1},
    )
    assert completed_run.status == "completed"
    assert completed_run.pipeline_metrics["alerts_created"] == 1


def test_fts5_search_and_structured_filters(repo: EventMemoryRepository) -> None:
    repo.create_patrol_run(
        PatrolRun(
            run_id="run_fts",
            video_path="data/videos/fts.mp4",
            fps_source=30.0,
            fps_analyzed=2.0,
            status="completed",
        )
    )
    repo.create_frame(
        Frame(
            frame_id="run_fts_f001",
            run_id="run_fts",
            frame_index=1,
            timestamp_sec=2.0,
            width=1280,
            height=720,
        )
    )
    repo.create_frame(
        Frame(
            frame_id="run_fts_f002",
            run_id="run_fts",
            frame_index=2,
            timestamp_sec=40.0,
            width=1280,
            height=720,
        )
    )

    evt_person = _sample_event(
        event_id="evt_fts_1",
        run_id="run_fts",
        zone_id="zone_restricted_yard",
        frame_ids=["run_fts_f001"],
        summary_text="Person loitering near fenced server yard.",
        vlm_summary="Individual wearing high-visibility vest near gate.",
        rule_id="RULE_LOITERING",
    )
    evt_vehicle = _sample_event(
        event_id="evt_fts_2",
        run_id="run_fts",
        zone_id="zone_entrance",
        frame_ids=["run_fts_f002"],
        summary_text="White delivery van stopped near main entrance.",
        vlm_summary="Box truck idling beside entrance barrier.",
        rule_id="RULE_PERIMETER_VEHICLE_STOP",
    )
    repo.create_event(evt_person)
    repo.create_event(evt_vehicle)

    # Add review note and verify FTS5 indexes updated review_notes
    repo.add_event_review(
        EventReview(
            review_id="rev_fts_1",
            event_id="evt_fts_2",
            new_status="false_positive",
            reviewer="op_alice",
            notes="Scheduled courier delivery cleared by guardhouse.",
        )
    )

    # Search by VLM text
    vest_hits = repo.search_events_fts("visibility vest")
    assert [e.event_id for e in vest_hits] == ["evt_fts_1"]

    # Search by review note appended after event creation
    courier_hits = repo.search_events_fts("courier guardhouse")
    assert [e.event_id for e in courier_hits] == ["evt_fts_2"]

    # Search with punctuation / special characters shouldn't raise FTS5 syntax error
    punct_hits = repo.search_events_fts("zone-entrance: van? (idling)")
    assert [e.event_id for e in punct_hits] == ["evt_fts_2"]

    # Combined FTS + structured filter
    filtered = repo.search_events_fts("entrance", zone_id="zone_restricted_yard")
    assert filtered == []

    by_status = repo.list_events(review_status="false_positive")
    assert [e.event_id for e in by_status] == ["evt_fts_2"]
