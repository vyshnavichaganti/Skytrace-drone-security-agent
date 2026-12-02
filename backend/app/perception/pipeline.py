"""Integrated perception pipeline: Video -> Frames -> Detection -> Tracking -> VLM -> DB."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import cv2
from pydantic import BaseModel, Field

from backend.app.config import Settings, get_settings
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.detector import (
    BaseObjectDetector,
    DetectorInferenceError,
    UltralyticsYOLODetector,
)
from backend.app.perception.tracker import IntraClipTrackManager, TrackHistory
from backend.app.perception.unified import visual_to_unified_observations
from backend.app.perception.video_ingest import VideoIngestError, index_patrol_video
from backend.app.perception.vlm_client import (
    GeminiVisionProvider,
    ResilientVLMClient,
    select_representative_frames,
)
from backend.app.schemas import (
    Detection,
    Frame,
    PatrolRun,
    TelemetryOrigin,
    TelemetrySample,
    UnifiedObservation,
    VLMAnalysisRecord,
    VideoOrigin,
)


class PerceptionPipelineResult(BaseModel):
    """Complete output of running perception and VLM enrichment on a patrol video."""

    run: PatrolRun
    frames: list[Frame]
    detections: list[Detection]
    track_histories: list[TrackHistory]
    vlm_analyses: list[VLMAnalysisRecord]
    observations: list[UnifiedObservation] = Field(default_factory=list)
    telemetry_count: int = Field(ge=0)


def build_default_detector(settings: Settings) -> UltralyticsYOLODetector:
    """Create CPU-compatible YOLO detector from environment configuration."""
    return UltralyticsYOLODetector(
        weights_path=settings.yolo_weights,
        device=settings.yolo_device,
        conf_threshold=settings.det_conf_threshold,
        low_conf_threshold=settings.low_conf_threshold,
        tracker_config=settings.yolo_tracker_config,
        ultralytics_config_dir=settings.artifacts_dir / "ultralytics_cfg",
    )


def build_default_vlm_client(settings: Settings) -> ResilientVLMClient:
    """Create Gemini Vision client with automatic deterministic fallback."""
    primary = (
        GeminiVisionProvider(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_vlm_model,
            timeout_sec=settings.vlm_timeout_sec,
        )
        if settings.has_gemini_key and settings.gemini_api_key
        else None
    )
    return ResilientVLMClient(primary=primary)


def run_perception_pipeline(
    repo: EventMemoryRepository,
    run_id: str,
    video_path: Union[Path, str],
    *,
    settings: Optional[Settings] = None,
    artifacts_dir: Optional[Union[Path, str]] = None,
    telemetry_samples: Optional[list[TelemetrySample]] = None,
    video_origin: VideoOrigin = "observed_video",
    telemetry_origin: Optional[TelemetryOrigin] = None,
    target_fps: Optional[float] = None,
    detector: Optional[BaseObjectDetector] = None,
    vlm_client: Optional[ResilientVLMClient] = None,
    use_native_tracking: Optional[bool] = None,
    max_vlm_keyframes: Optional[int] = None,
    iou_threshold: float = 0.30,
    max_lost_steps: int = 3,
    start_wall_ts: Optional[datetime] = None,
) -> PerceptionPipelineResult:
    """Execute end-to-end Milestone 4 perception and persist all artifacts in SQLite."""
    cfg = settings or get_settings()
    resolved_artifacts = Path(artifacts_dir) if artifacts_dir is not None else cfg.artifacts_dir
    resolved_fps = target_fps if target_fps is not None else cfg.target_fps
    effective_native_tracking = (
        use_native_tracking if use_native_tracking is not None else (resolved_fps >= 5.0)
    )
    resolved_max_keyframes = (
        max_vlm_keyframes if max_vlm_keyframes is not None else cfg.vlm_max_keyframes
    )

    active_detector = detector or build_default_detector(cfg)
    active_detector.reset_tracker()
    active_vlm = vlm_client or build_default_vlm_client(cfg)

    # 1. Reuse Milestone 3 ingestion (creates PatrolRun, saves frames & aligned telemetry)
    index_result = index_patrol_video(
        repo=repo,
        run_id=run_id,
        video_path=video_path,
        artifacts_dir=resolved_artifacts,
        telemetry_samples=telemetry_samples,
        video_origin=video_origin,
        telemetry_origin=telemetry_origin,
        target_fps=resolved_fps,
        max_sync_delta_sec=cfg.max_telemetry_sync_delta_sec,
        start_wall_ts=start_wall_ts,
    )

    track_manager = IntraClipTrackManager(
        run_id=run_id,
        iou_threshold=iou_threshold,
        max_lost_steps=max_lost_steps,
    )
    all_detections: list[Detection] = []
    detections_by_frame: dict[str, list[Detection]] = {}
    native_tracking_used = False

    try:
        # 2. Run detection & intra-clip tracking across extracted frames
        for frame in index_result.frames:
            if not frame.keyframe_path:
                continue
            image_bgr = cv2.imread(frame.keyframe_path)
            if image_bgr is None or image_bgr.size == 0:
                raise VideoIngestError(
                    f"Failed to read indexed frame image '{frame.keyframe_path}' for frame '{frame.frame_id}'"
                )

            if effective_native_tracking and active_detector.supports_native_tracking:
                try:
                    raw_dets = active_detector.track_frame(image_bgr, frame.frame_id, run_id)
                    native_tracking_used = True
                except DetectorInferenceError:
                    # Fall back cleanly to detect_frame + SimpleIOUTracker if native tracker fails
                    raw_dets = active_detector.detect_frame(image_bgr, frame.frame_id, run_id)
            else:
                raw_dets = active_detector.detect_frame(image_bgr, frame.frame_id, run_id)

            tracked_dets = track_manager.process_frame(frame, raw_dets)
            if tracked_dets:
                repo.add_detections(tracked_dets)
                all_detections.extend(tracked_dets)
            detections_by_frame[frame.frame_id] = tracked_dets

        # 3. Persist finalized intra-clip track summaries
        track_histories = track_manager.build_track_histories()
        persisted_histories: list[TrackHistory] = []
        for history in track_histories:
            saved_track = repo.upsert_track(history.track)
            persisted_histories.append(history.model_copy(update={"track": saved_track}))

        # 4. Run selective VLM contextualization on representative keyframes
        keyframes = select_representative_frames(
            index_result.frames,
            detections_by_frame,
            max_keyframes=resolved_max_keyframes,
        )
        vlm_records: list[VLMAnalysisRecord] = []
        for kf in keyframes:
            if not kf.keyframe_path:
                continue
            vlm_record = active_vlm.analyze_frame(
                kf,
                kf.keyframe_path,
                detections_by_frame.get(kf.frame_id, []),
            )
            repo.save_vlm_analysis(vlm_record)
            vlm_records.append(vlm_record)

        # 4b. Emit and persist canonical UnifiedObservations for downstream intelligence
        vlm_by_frame = {v.frame_id: v for v in vlm_records}
        unified_observations = visual_to_unified_observations(
            index_result.frames,
            detections_by_frame,
            vlm_by_frame=vlm_by_frame,
        )
        if unified_observations:
            repo.add_observations(unified_observations)

        # 5. Update PatrolRun metrics preserving Milestone 3 ingestion metrics
        high_conf_count = sum(1 for d in all_detections if d.confidence_tier == "high")
        low_conf_count = len(all_detections) - high_conf_count
        vlm_ok_count = sum(1 for v in vlm_records if v.status == "ok")
        vlm_fallback_count = sum(1 for v in vlm_records if v.status != "ok")

        merged_metrics = dict(index_result.run.pipeline_metrics)
        merged_metrics.update(
            {
                "detector_model": active_detector.model_name,
                "tracking_mode": "native_or_hybrid" if native_tracking_used else "simple_iou",
                "detections_count": len(all_detections),
                "high_conf_detections": high_conf_count,
                "low_conf_detections": low_conf_count,
                "tracks_count": len(persisted_histories),
                "vlm_keyframes_selected": len(keyframes),
                "vlm_ok_count": vlm_ok_count,
                "vlm_fallback_count": vlm_fallback_count,
                "observations_count": len(unified_observations),
            }
        )
        updated_run = repo.update_patrol_run(
            run_id=run_id,
            status="completed",
            completed_at=datetime.now(timezone.utc),
            pipeline_metrics=merged_metrics,
        )

        return PerceptionPipelineResult(
            run=updated_run,
            frames=index_result.frames,
            detections=all_detections,
            track_histories=persisted_histories,
            vlm_analyses=vlm_records,
            observations=unified_observations,
            telemetry_count=index_result.telemetry_count,
        )
    except Exception as exc:
        err_metrics = dict(index_result.run.pipeline_metrics)
        err_metrics["perception_error"] = str(exc)
        repo.update_patrol_run(
            run_id=run_id,
            status="failed",
            completed_at=datetime.now(timezone.utc),
            pipeline_metrics=err_metrics,
        )
        raise
