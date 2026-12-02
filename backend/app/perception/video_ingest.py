"""OpenCV video frame extraction, deterministic indexing, and telemetry alignment."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    import cv2

from backend.app.memory.repository import EventMemoryRepository
from backend.app.schemas import (
    Frame,
    PatrolRun,
    TelemetryOrigin,
    TelemetrySample,
    VideoOrigin,
)
from backend.app.telemetry.sync import TelemetrySynchronizer

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class VideoIngestError(Exception):
    """Base exception for video reading and frame indexing failures."""


class UnsupportedVideoError(VideoIngestError):
    """Raised when a video file path or container format is unsupported."""


class CorruptVideoError(VideoIngestError):
    """Raised when a video stream is unreadable or yields zero valid frames."""


class VideoMetadata(BaseModel):
    """Stream properties inspected from a video file."""

    video_path: str
    fps_source: float = Field(gt=0.0)
    frame_count_header: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    duration_est_sec: float = Field(ge=0.0)


class ExtractedFrameRecord(BaseModel):
    """In-memory metadata for a single sampled and saved video frame."""

    frame_id: str
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    wall_ts_utc: Optional[datetime] = None
    image_path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class VideoExtractionResult(BaseModel):
    """Result summary of sampling and saving frames from a video file."""

    metadata: VideoMetadata
    frames: list[ExtractedFrameRecord]
    frames_read: int = Field(ge=0)
    dropped_frames: int = Field(ge=0)
    target_fps: float = Field(gt=0.0)


class PatrolIndexResult(BaseModel):
    """Persisted patrol indexing summary returned by index_patrol_video."""

    run: PatrolRun
    frames: list[Frame]
    telemetry_count: int = Field(ge=0)
    dropped_frames: int = Field(ge=0)


def make_frame_id(run_id: str, frame_index: int) -> str:
    """Return deterministic frame identifier scoped to a patrol run."""
    return f"{run_id}_f{frame_index:06d}"


def _require_cv2() -> Any:
    """Lazily import OpenCV so non-video API startup does not require opencv-python."""
    try:
        import cv2
    except ImportError as exc:
        raise VideoIngestError(
            "OpenCV (opencv-python) is required for video frame extraction."
        ) from exc
    return cv2


def _open_capture(video_path: Union[Path, str]) -> tuple[Path, "cv2.VideoCapture"]:
    cv2 = _require_cv2()
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise UnsupportedVideoError(f"Video file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise UnsupportedVideoError(
            f"Unsupported video extension '{path.suffix}'; supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise CorruptVideoError(f"OpenCV failed to open video stream: {path}")
    return path, cap


def probe_video(video_path: Union[Path, str]) -> VideoMetadata:
    """Inspect video stream metadata without extracting frames."""
    cv2 = _require_cv2()
    path, cap = _open_capture(video_path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

        if fps <= 0.0 or width <= 0 or height <= 0:
            raise CorruptVideoError(
                f"Invalid stream properties for '{path}': fps={fps}, width={width}, height={height}"
            )

        duration_est = round(frame_count / fps, 6) if frame_count > 0 else 0.0
        return VideoMetadata(
            video_path=str(path),
            fps_source=fps,
            frame_count_header=frame_count,
            width=width,
            height=height,
            duration_est_sec=duration_est,
        )
    finally:
        cap.release()


def extract_frames(
    video_path: Union[Path, str],
    run_id: str,
    output_dir: Union[Path, str],
    *,
    target_fps: float = 2.0,
    start_wall_ts: Optional[datetime] = None,
    jpeg_quality: int = 90,
) -> VideoExtractionResult:
    """Read video via OpenCV, sample at target_fps, and save deterministic JPEG frames."""
    if target_fps <= 0.0:
        raise ValueError("target_fps must be > 0.0")

    cv2 = _require_cv2()
    metadata = probe_video(video_path)
    effective_fps = min(target_fps, metadata.fps_source)
    sample_period_sec = 1.0 / effective_fps

    run_frames_dir = Path(output_dir) / run_id
    run_frames_dir.mkdir(parents=True, exist_ok=True)

    _, cap = _open_capture(video_path)
    extracted: list[ExtractedFrameRecord] = []
    frames_read = 0
    dropped_frames = 0
    frame_index = 0
    next_sample_ts = 0.0

    try:
        while True:
            ok, bgr_frame = cap.read()
            if not ok or bgr_frame is None or bgr_frame.size == 0:
                # Reached end of stream cleanly if we already decoded frames up to header count
                if metadata.frame_count_header > 0 and frame_index < metadata.frame_count_header:
                    dropped_frames += 1
                break

            frames_read += 1
            timestamp_sec = round(frame_index / metadata.fps_source, 6)

            if timestamp_sec + 1e-9 >= next_sample_ts:
                frame_id = make_frame_id(run_id, frame_index)
                frame_file = run_frames_dir / f"{frame_id}.jpg"
                encoded_ok = cv2.imwrite(
                    str(frame_file),
                    bgr_frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
                )
                if not encoded_ok:
                    raise VideoIngestError(f"Failed to write extracted frame image: {frame_file}")

                wall_ts = (
                    start_wall_ts + timedelta(seconds=timestamp_sec)
                    if start_wall_ts is not None
                    else None
                )
                h, w = bgr_frame.shape[:2]
                extracted.append(
                    ExtractedFrameRecord(
                        frame_id=frame_id,
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        wall_ts_utc=wall_ts,
                        image_path=str(frame_file),
                        width=int(w),
                        height=int(h),
                    )
                )
                while next_sample_ts <= timestamp_sec + 1e-9:
                    next_sample_ts += sample_period_sec

            frame_index += 1

        if not extracted:
            raise CorruptVideoError(f"Video stream yielded zero valid frames: {video_path}")

        return VideoExtractionResult(
            metadata=metadata,
            frames=extracted,
            frames_read=frames_read,
            dropped_frames=dropped_frames,
            target_fps=effective_fps,
        )
    finally:
        cap.release()


def index_patrol_video(
    repo: EventMemoryRepository,
    run_id: str,
    video_path: Union[Path, str],
    artifacts_dir: Union[Path, str],
    *,
    telemetry_samples: Optional[list[TelemetrySample]] = None,
    video_origin: VideoOrigin = "observed_video",
    telemetry_origin: Optional[TelemetryOrigin] = None,
    target_fps: float = 2.0,
    exact_match_tolerance_sec: float = 0.5,
    max_sync_delta_sec: float = 2.0,
    start_wall_ts: Optional[datetime] = None,
) -> PatrolIndexResult:
    """Index video frames and synchronized telemetry into EventMemoryRepository."""
    metadata = probe_video(video_path)
    effective_fps = min(target_fps, metadata.fps_source)

    samples = telemetry_samples or []
    if telemetry_origin is None:
        resolved_tel_origin: TelemetryOrigin = (
            samples[0].data_origin if samples else "none"
        )
    else:
        resolved_tel_origin = telemetry_origin

    repo.create_patrol_run(
        PatrolRun(
            run_id=run_id,
            video_path=str(Path(video_path)),
            video_origin=video_origin,
            telemetry_origin=resolved_tel_origin,
            fps_source=metadata.fps_source,
            fps_analyzed=effective_fps,
            status="running",
        )
    )

    try:
        saved_samples = repo.add_telemetry_samples(
            [s.model_copy(update={"run_id": run_id}) for s in samples]
        )
        synchronizer = TelemetrySynchronizer(
            saved_samples,
            exact_match_tolerance_sec=exact_match_tolerance_sec,
            max_sync_delta_sec=max_sync_delta_sec,
        )

        frames_root = Path(artifacts_dir) / "frames"
        extraction = extract_frames(
            video_path,
            run_id,
            frames_root,
            target_fps=effective_fps,
            start_wall_ts=start_wall_ts,
        )

        persisted_frames: list[Frame] = []
        quality_counts = {"matched": 0, "interpolated": 0, "missing": 0}

        for rec in extraction.frames:
            synced = synchronizer.sync(rec.timestamp_sec)
            quality_counts[synced.telemetry_quality] += 1
            frame_model = Frame(
                frame_id=rec.frame_id,
                run_id=run_id,
                frame_index=rec.frame_index,
                timestamp_sec=rec.timestamp_sec,
                wall_ts_utc=rec.wall_ts_utc,
                telemetry_sample_id=synced.nearest_sample_id,
                telemetry_quality=synced.telemetry_quality,
                keyframe_path=rec.image_path,
                width=rec.width,
                height=rec.height,
            )
            persisted_frames.append(repo.create_frame(frame_model))

        metrics = {
            "frames_read": extraction.frames_read,
            "frames_indexed": len(persisted_frames),
            "dropped_frames": extraction.dropped_frames,
            "telemetry_samples_count": len(saved_samples),
            "matched_telemetry_frames": quality_counts["matched"],
            "interpolated_telemetry_frames": quality_counts["interpolated"],
            "missing_telemetry_frames": quality_counts["missing"],
        }
        updated_run = repo.update_patrol_run(
            run_id=run_id,
            status="completed",
            completed_at=datetime.now(timezone.utc),
            pipeline_metrics=metrics,
        )
        return PatrolIndexResult(
            run=updated_run,
            frames=persisted_frames,
            telemetry_count=len(saved_samples),
            dropped_frames=extraction.dropped_frames,
        )
    except Exception as exc:
        repo.update_patrol_run(
            run_id=run_id,
            status="failed",
            completed_at=datetime.now(timezone.utc),
            pipeline_metrics={"error": str(exc)},
        )
        raise
