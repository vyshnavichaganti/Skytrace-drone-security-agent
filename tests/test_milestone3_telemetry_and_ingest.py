"""Milestone 3 tests: telemetry simulation, CSV/JSON loading, binary-search sync, and OpenCV frame indexing."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.video_ingest import (
    CorruptVideoError,
    UnsupportedVideoError,
    extract_frames,
    index_patrol_video,
    make_frame_id,
)
from backend.app.schemas import TelemetrySample
from backend.app.telemetry.loader import TelemetryLoadError, load_telemetry_file
from backend.app.telemetry.simulator import (
    export_telemetry_csv,
    export_telemetry_json,
    generate_simulated_telemetry,
)
from backend.app.telemetry.sync import TelemetrySynchronizer


def _create_test_video(
    path: Path,
    *,
    fps: float = 10.0,
    num_frames: int = 30,
    width: int = 320,
    height: int = 240,
) -> Path:
    """Create a deterministic synthetic AVI/MJPG video for OpenCV ingestion tests."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Failed to initialize VideoWriter for {path}"
    try:
        for i in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = ((i * 7) % 255, 60, 120)
            cv2.putText(
                frame,
                f"F{i}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_telemetry_simulator_generates_labeled_samples() -> None:
    samples = generate_simulated_telemetry(
        run_id="sim_run",
        duration_sec=10.0,
        sampling_hz=2.0,
        patrol_pattern="perimeter_loop",
    )
    assert len(samples) == 21
    assert samples[0].timestamp_sec == 0.0
    assert samples[-1].timestamp_sec == 10.0
    for s in samples:
        assert s.data_origin == "simulated_telemetry"
        assert s.lat is not None and -90.0 <= s.lat <= 90.0
        assert s.lon is not None and -180.0 <= s.lon <= 180.0
        assert s.alt_m is not None and s.alt_m > 0.0
        assert s.heading_deg is not None and 0.0 <= s.heading_deg <= 360.0
        assert s.speed_mps is not None and s.speed_mps >= 0.0

    hover = generate_simulated_telemetry(
        run_id="sim_hover",
        duration_sec=4.0,
        sampling_hz=1.0,
        patrol_pattern="hover_entrance",
    )
    assert len(hover) == 5
    assert all(s.camera_zone_hint == "zone_entrance" for s in hover)


def test_telemetry_csv_and_json_loading_roundtrip(tmp_path: Path) -> None:
    generated = generate_simulated_telemetry("run_io", duration_sec=5.0, sampling_hz=1.0)

    json_path = export_telemetry_json(generated, tmp_path / "telemetry.json")
    csv_path = export_telemetry_csv(generated, tmp_path / "telemetry.csv")

    from_json = load_telemetry_file(json_path, run_id="run_loaded")
    from_csv = load_telemetry_file(csv_path, run_id="run_loaded")

    assert len(from_json) == len(generated)
    assert len(from_csv) == len(generated)
    assert from_json[2].timestamp_sec == pytest.approx(generated[2].timestamp_sec)
    assert from_csv[2].lat == pytest.approx(generated[2].lat)
    assert all(s.data_origin == "simulated_telemetry" for s in from_json)
    assert all(s.data_origin == "simulated_telemetry" for s in from_csv)

    # Error handling for missing/invalid telemetry files
    with pytest.raises(TelemetryLoadError):
        load_telemetry_file(tmp_path / "missing.json", run_id="run_x")

    bad_ext = tmp_path / "telemetry.txt"
    bad_ext.write_text("bad", encoding="utf-8")
    with pytest.raises(TelemetryLoadError):
        load_telemetry_file(bad_ext, run_id="run_x")

    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(TelemetryLoadError):
        load_telemetry_file(bad_json, run_id="run_x")


def test_telemetry_synchronizer_matched_interpolated_and_missing() -> None:
    samples = [
        TelemetrySample(
            sample_id=10,
            run_id="r_sync",
            timestamp_sec=0.0,
            lat=37.0,
            lon=-122.0,
            alt_m=20.0,
            heading_deg=350.0,
            speed_mps=2.0,
            data_origin="simulated_telemetry",
        ),
        TelemetrySample(
            sample_id=11,
            run_id="r_sync",
            timestamp_sec=2.0,
            lat=37.002,
            lon=-122.002,
            alt_m=24.0,
            heading_deg=10.0,
            speed_mps=4.0,
            data_origin="simulated_telemetry",
        ),
        TelemetrySample(
            sample_id=12,
            run_id="r_sync",
            timestamp_sec=10.0,
            lat=37.01,
            lon=-122.01,
            alt_m=30.0,
            heading_deg=90.0,
            speed_mps=5.0,
            data_origin="simulated_telemetry",
        ),
    ]
    syncer = TelemetrySynchronizer(
        samples,
        exact_match_tolerance_sec=0.25,
        max_sync_delta_sec=2.0,
    )

    # Matched within tolerance
    matched = syncer.sync(0.1)
    assert matched.telemetry_quality == "matched"
    assert matched.nearest_sample_id == 10
    assert matched.sample is not None and matched.sample.lat == 37.0

    # Interpolated midpoint (1.0s between 0.0s and 2.0s), including circular heading wrap 350 -> 10 => 0.0
    interp = syncer.sync(1.0)
    assert interp.telemetry_quality == "interpolated"
    assert interp.sample is not None
    assert interp.sample.lat == pytest.approx(37.001)
    assert interp.sample.alt_m == pytest.approx(22.0)
    assert interp.sample.heading_deg == pytest.approx(0.0)
    assert interp.sample.data_origin == "simulated_telemetry"

    # Missing inside large telemetry gap (2.0s to 10.0s -> at 6.0s delta is 4.0s > max 2.0s)
    gap_missing = syncer.sync(6.0)
    assert gap_missing.telemetry_quality == "missing"
    assert gap_missing.nearest_sample_id is None
    assert gap_missing.sample is None

    # Missing when telemetry is completely absent
    empty_syncer = TelemetrySynchronizer([])
    empty_res = empty_syncer.sync(3.5)
    assert empty_res.telemetry_quality == "missing"
    assert empty_res.nearest_sample_id is None
    assert empty_res.sample is None


def test_video_frame_extraction_and_corrupt_handling(tmp_path: Path) -> None:
    video_path = _create_test_video(
        tmp_path / "patrol.avi",
        fps=10.0,
        num_frames=30,
        width=320,
        height=240,
    )
    out_dir = tmp_path / "artifacts" / "frames"
    start_ts = datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc)

    res = extract_frames(
        video_path,
        run_id="run_vid",
        output_dir=out_dir,
        target_fps=2.0,
        start_wall_ts=start_ts,
    )

    assert res.metadata.fps_source == pytest.approx(10.0)
    assert res.metadata.width == 320
    assert res.metadata.height == 240
    assert res.frames_read == 30
    assert res.dropped_frames == 0
    assert len(res.frames) == 6
    assert [f.frame_index for f in res.frames] == [0, 5, 10, 15, 20, 25]
    assert [f.timestamp_sec for f in res.frames] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    assert res.frames[0].frame_id == make_frame_id("run_vid", 0)
    assert res.frames[1].frame_id == make_frame_id("run_vid", 5)
    assert res.frames[2].wall_ts_utc == datetime(2026, 12, 1, 9, 0, 1, tzinfo=timezone.utc)
    for f in res.frames:
        assert Path(f.image_path).exists()

    # Non-existent video
    with pytest.raises(UnsupportedVideoError):
        extract_frames(tmp_path / "does_not_exist.avi", "r1", out_dir)

    # Unsupported extension
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not a video", encoding="utf-8")
    with pytest.raises(UnsupportedVideoError):
        extract_frames(txt_file, "r1", out_dir)

    # Corrupt video bytes
    corrupt_file = tmp_path / "corrupt.mp4"
    corrupt_file.write_bytes(b"not-valid-mp4-container-bytes-000000")
    with pytest.raises(CorruptVideoError):
        extract_frames(corrupt_file, "r1", out_dir)


def test_index_patrol_video_database_persistence_and_provenance(
    repo: EventMemoryRepository,
    tmp_path: Path,
) -> None:
    video_path = _create_test_video(
        tmp_path / "patrol_sync.avi",
        fps=10.0,
        num_frames=50,  # 5.0 seconds
        width=320,
        height=240,
    )

    # Provide partial simulated telemetry (at t=0.0s and t=2.0s only) so:
    # t=0.0 -> matched, t=1.0 -> interpolated, t=2.0 -> matched, t=3.0..4.0 -> missing (beyond 2.0s)
    partial_samples = [
        TelemetrySample(
            run_id="ignored_will_be_overwritten",
            timestamp_sec=0.0,
            lat=37.4219,
            lon=-122.0840,
            alt_m=25.0,
            heading_deg=90.0,
            speed_mps=3.0,
            data_origin="simulated_telemetry",
        ),
        TelemetrySample(
            run_id="ignored_will_be_overwritten",
            timestamp_sec=2.0,
            lat=37.4221,
            lon=-122.0842,
            alt_m=26.0,
            heading_deg=95.0,
            speed_mps=3.2,
            data_origin="simulated_telemetry",
        ),
    ]

    result = index_patrol_video(
        repo=repo,
        run_id="run_db_sync",
        video_path=video_path,
        artifacts_dir=tmp_path / "artifacts",
        telemetry_samples=partial_samples,
        video_origin="observed_video",
        target_fps=1.0,
        exact_match_tolerance_sec=0.25,
        max_sync_delta_sec=1.5,
    )

    assert result.run.status == "completed"
    assert result.run.video_origin == "observed_video"
    assert result.run.telemetry_origin == "simulated_telemetry"
    assert result.telemetry_count == 2

    db_run = repo.get_patrol_run("run_db_sync")
    assert db_run is not None
    assert db_run.pipeline_metrics["frames_indexed"] == 5

    db_frames = repo.list_frames("run_db_sync")
    assert len(db_frames) == 5
    qualities = [f.telemetry_quality for f in db_frames]
    assert qualities == ["matched", "interpolated", "matched", "missing", "missing"]
    assert db_frames[0].telemetry_sample_id is not None
    assert db_frames[3].telemetry_sample_id is None
    assert db_frames[4].telemetry_sample_id is None

    # Video without any telemetry records telemetry_origin='none' and missing quality
    no_tel = index_patrol_video(
        repo=repo,
        run_id="run_no_tel",
        video_path=video_path,
        artifacts_dir=tmp_path / "artifacts",
        telemetry_samples=None,
        target_fps=1.0,
    )
    assert no_tel.run.telemetry_origin == "none"
    assert all(f.telemetry_quality == "missing" and f.telemetry_sample_id is None for f in no_tel.frames)
