"""Reproducible perception audit & validation runner (deterministic offline & real YOLO/VLM).

Never touches data/skytrace.db. Runs all SQLite and artifact outputs inside an isolated
temporary directory unless --samples-dir is provided to export annotated sample frames.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import Settings, get_settings
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.detector import (
    DeterministicVisualStubDetector,
    DetectorLoadError,
    UltralyticsYOLODetector,
)
from backend.app.perception.pipeline import run_perception_pipeline
from backend.app.perception.vlm_client import GeminiVisionProvider, ResilientVLMClient
from backend.app.schemas import Detection, Frame
from backend.app.telemetry.simulator import generate_simulated_telemetry


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def _create_synthetic_patrol_clip(path: Path, *, num_frames: int = 12, fps: float = 2.0) -> Path:
    """Create a deterministic moving-target AVI clip requiring zero external media."""
    w, h = 640, 360
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter at {path}")
    try:
        for idx in range(num_frames):
            img = np.full((h, w, 3), 28, dtype=np.uint8)
            cv2.line(img, (0, 260), (w, 260), (65, 75, 85), 2)
            x1 = 60 + idx * 14
            y1 = 135
            x2 = min(w - 20, x1 + 64)
            y2 = 255
            cv2.rectangle(img, (x1, y1), (x2, y2), (220, 230, 235), -1)
            writer.write(img)
    finally:
        writer.release()
    return path


def _draw_annotated_frame(
    image_path: Path,
    detections: list[Detection],
    out_path: Path,
    *,
    header_text: str,
) -> None:
    """Draw normalized bounding boxes, labels, confidence, and tracker_id onto frame image."""
    img = cv2.imread(str(image_path))
    if img is None:
        return
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 28), (18, 24, 34), -1)
    cv2.putText(
        img,
        header_text,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 245, 255),
        1,
        cv2.LINE_AA,
    )
    for det in detections:
        x1 = max(0, min(w - 1, int(round(det.x1 * w))))
        y1 = max(0, min(h - 1, int(round(det.y1 * h))))
        x2 = max(x1 + 1, min(w, int(round(det.x2 * w))))
        y2 = max(y1 + 1, min(h, int(round(det.y2 * h))))
        color = (0, 215, 110) if det.confidence_tier == "high" else (0, 180, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        tid_label = f"id={det.tracker_id}" if det.tracker_id is not None else "id=none"
        label = f"{det.class_name} {det.confidence:.2f} ({tid_label})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        tx = max(0, min(w - tw - 8, x1))
        ty = max(44, y1 - 6)
        cv2.rectangle(img, (tx, max(28, ty - th - 4)), (min(w, tx + tw + 8), ty + 4), color, -1)
        cv2.putText(
            img,
            label,
            (tx + 4, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (15, 20, 25),
            1,
            cv2.LINE_AA,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def run_deterministic_visual_demo(
    *,
    samples_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run an offline visual perception demo requiring zero YOLO weights and zero API keys."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        repo = EventMemoryRepository(tmp_path / "det_visual_demo.db")
        clip_path = _create_synthetic_patrol_clip(tmp_path / "synthetic_patrol.avi", num_frames=10, fps=2.0)
        telemetry = generate_simulated_telemetry(
            run_id="run_det_visual_demo",
            duration_sec=5.0,
            sampling_hz=1.0,
        )
        res = run_perception_pipeline(
            repo=repo,
            run_id="run_det_visual_demo",
            video_path=clip_path,
            artifacts_dir=tmp_path / "artifacts",
            telemetry_samples=telemetry,
            video_origin="synthetic_scenario",
            target_fps=2.0,
            detector=DeterministicVisualStubDetector(class_name="person"),
            vlm_client=ResilientVLMClient(primary=None),
            use_native_tracking=False,
            max_vlm_keyframes=3,
            start_wall_ts=datetime(2026, 6, 15, 14, 0, 0, tzinfo=timezone.utc),
        )
        corr = TemporalEventCorrelator(repo).process_observations(res.observations)

        saved_samples: list[str] = []
        if samples_dir is not None and res.frames:
            dets_by_frame = {
                f.frame_id: [d for d in res.detections if d.frame_id == f.frame_id]
                for f in res.frames
            }
            for f in (res.frames[0], res.frames[len(res.frames) // 2], res.frames[-1]):
                if f.keyframe_path:
                    out_img = samples_dir / f"det_stub_f{f.frame_index:06d}.jpg"
                    _draw_annotated_frame(
                        Path(f.keyframe_path),
                        dets_by_frame[f.frame_id],
                        out_img,
                        header_text=f"deterministic_cv_stub | t={f.timestamp_sec:.1f}s | {f.telemetry_quality}",
                    )
                    saved_samples.append(str(out_img))

        return {
            "mode": "deterministic_offline_visual_demo",
            "requires_model_download": False,
            "requires_api_key": False,
            "detector_model": res.run.pipeline_metrics.get("detector_model"),
            "tracking_mode": res.run.pipeline_metrics.get("tracking_mode"),
            "frames_processed": len(res.frames),
            "detections_count": len(res.detections),
            "tracks_count": len(res.track_histories),
            "track_continuity_scores": [h.track.continuity_score for h in res.track_histories],
            "vlm_fallback_count": res.run.pipeline_metrics.get("vlm_fallback_count"),
            "observations_count": len(res.observations),
            "events_count": len(corr.events),
            "alerts_count": len(corr.alerts_created),
            "sample_annotated_frames": saved_samples,
            "runtime_sec": round(time.perf_counter() - t0, 4),
        }


def run_real_perception_audit(
    *,
    video_path: Optional[Path] = None,
    weights_path: Optional[str] = None,
    target_fps: float = 0.6,
    samples_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run real OpenCV + YOLOv8n + ByteTrack + optional live Gemini Vision validation."""
    cfg = get_settings()
    target_video = video_path or (cfg.videos_dir / "vtest_25s.avi")
    resolved_weights = weights_path or cfg.yolo_weights
    samples_root = samples_dir or (PROJECT_ROOT / "benchmarks" / "results" / "perception_samples")

    report: dict[str, Any] = {
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "ultralytics": _pkg_version("ultralytics"),
            "opencv_python": _pkg_version("opencv-python"),
            "torch": _pkg_version("torch"),
            "google_genai": _pkg_version("google-genai"),
            "yolo_weights": resolved_weights,
            "weights_exists_locally": Path(resolved_weights).exists(),
            "gemini_api_key_configured": cfg.has_gemini_key,
        },
        "video_path": str(target_video),
        "video_exists": target_video.exists(),
    }

    if not target_video.exists():
        report["yolo_status"] = "not_validated_missing_video"
        report["gemini_vision_status"] = (
            "not_validated_missing_credentials" if not cfg.has_gemini_key else "not_executed"
        )
        return report

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        repo = EventMemoryRepository(tmp_path / "real_validation.db")
        detector = UltralyticsYOLODetector(
            weights_path=resolved_weights,
            device=cfg.yolo_device,
            conf_threshold=cfg.det_conf_threshold,
            low_conf_threshold=cfg.low_conf_threshold,
            tracker_config=cfg.yolo_tracker_config,
            ultralytics_config_dir=tmp_path / "ultralytics_cfg",
        )

        # Configure VLM cleanly: live Gemini only when key is configured, otherwise deterministic fallback
        if cfg.has_gemini_key and cfg.gemini_api_key:
            vlm_client = ResilientVLMClient(
                primary=GeminiVisionProvider(
                    api_key=cfg.gemini_api_key,
                    model_name=cfg.gemini_vlm_model,
                    timeout_sec=cfg.vlm_timeout_sec,
                )
            )
            gemini_status_if_ok = "validated"
        else:
            vlm_client = ResilientVLMClient(primary=None)
            gemini_status_if_ok = "not_validated_missing_credentials"

        t0 = time.perf_counter()
        try:
            result = run_perception_pipeline(
                repo=repo,
                run_id="run_real_audit",
                video_path=target_video,
                settings=cfg,
                artifacts_dir=tmp_path / "artifacts",
                video_origin="observed_video",
                target_fps=target_fps,
                detector=detector,
                vlm_client=vlm_client,
                use_native_tracking=True,
                max_vlm_keyframes=6,
                start_wall_ts=datetime(2026, 6, 15, 10, 0, 0, tzinfo=timezone.utc),
            )
        except DetectorLoadError as exc:
            report["yolo_status"] = f"not_validated_weights_unavailable: {exc}"
            report["gemini_vision_status"] = gemini_status_if_ok
            return report

        runtime_sec = round(time.perf_counter() - t0, 3)

        dets_by_frame: dict[str, list[Detection]] = {f.frame_id: [] for f in result.frames}
        for d in result.detections:
            dets_by_frame.setdefault(d.frame_id, []).append(d)

        # Save annotated sample frames for direct visual inspection
        sample_indices = sorted(
            {
                0,
                max(0, len(result.frames) // 4),
                max(0, len(result.frames) // 2),
                max(0, (3 * len(result.frames)) // 4),
                max(0, len(result.frames) - 1),
            }
        )
        saved_samples: list[dict[str, Any]] = []
        for idx in sample_indices:
            if idx >= len(result.frames):
                continue
            fr: Frame = result.frames[idx]
            if not fr.keyframe_path:
                continue
            out_img = samples_root / f"vtest_f{fr.frame_index:06d}_annotated.jpg"
            frame_dets = dets_by_frame.get(fr.frame_id, [])
            _draw_annotated_frame(
                Path(fr.keyframe_path),
                frame_dets,
                out_img,
                header_text=(
                    f"{detector.model_name} | frame={fr.frame_index} t={fr.timestamp_sec:.1f}s "
                    f"dets={len(frame_dets)}"
                ),
            )
            saved_samples.append(
                {
                    "frame_id": fr.frame_id,
                    "frame_index": fr.frame_index,
                    "timestamp_sec": fr.timestamp_sec,
                    "annotated_path": str(out_img.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "detections_count": len(frame_dets),
                }
            )

        frame_lookup = {f.frame_id: f for f in result.frames}
        per_frame_detections = [
            {
                "frame_index": frame_lookup[d.frame_id].frame_index,
                "timestamp_sec": frame_lookup[d.frame_id].timestamp_sec,
                "wall_ts_utc": (
                    frame_lookup[d.frame_id].wall_ts_utc.isoformat()
                    if frame_lookup[d.frame_id].wall_ts_utc
                    else None
                ),
                "class_name": d.class_name,
                "confidence": d.confidence,
                "confidence_tier": d.confidence_tier,
                "tracker_id": d.tracker_id,
                "bbox": [d.x1, d.y1, d.x2, d.y2],
            }
            for d in result.detections
        ]

        track_summary = [
            {
                "tracker_id": h.track.tracker_id,
                "class_name": h.track.class_name,
                "first_ts_sec": h.track.first_ts_sec,
                "last_ts_sec": h.track.last_ts_sec,
                "frame_count": h.track.frame_count,
                "gap_count": h.track.gap_count,
                "continuity_score": h.track.continuity_score,
            }
            for h in result.track_histories
        ]

        vlm_records = [v.model_dump() for v in result.vlm_analyses]
        vlm_ok = sum(1 for v in result.vlm_analyses if v.status == "ok")
        if cfg.has_gemini_key:
            gemini_status = "validated" if vlm_ok > 0 else "failed_runtime_fallback"
        else:
            gemini_status = "not_validated_missing_credentials"

        # Second pass: SKYTRACE default target_fps=2.0 with auto tracker selection (SimpleIOUTracker)
        t_iou = time.perf_counter()
        result_2fps = run_perception_pipeline(
            repo=repo,
            run_id="run_real_audit_2fps_iou",
            video_path=target_video,
            settings=cfg,
            artifacts_dir=tmp_path / "artifacts_2fps",
            video_origin="observed_video",
            target_fps=2.0,
            detector=detector,
            vlm_client=vlm_client,
            use_native_tracking=None,
            max_vlm_keyframes=6,
            start_wall_ts=datetime(2026, 6, 15, 10, 0, 0, tzinfo=timezone.utc),
        )
        runtime_2fps = round(time.perf_counter() - t_iou, 3)
        dets_2fps_by_frame: dict[str, list[Detection]] = {f.frame_id: [] for f in result_2fps.frames}
        for d in result_2fps.detections:
            dets_2fps_by_frame.setdefault(d.frame_id, []).append(d)

        iou_sample_indices = sorted(
            {
                0,
                max(0, len(result_2fps.frames) // 5),
                max(0, len(result_2fps.frames) // 2),
                max(0, len(result_2fps.frames) - 3),
            }
        )
        iou_saved_samples: list[dict[str, Any]] = []
        for idx in iou_sample_indices:
            if idx >= len(result_2fps.frames):
                continue
            fr2 = result_2fps.frames[idx]
            if not fr2.keyframe_path:
                continue
            out_img2 = samples_root / f"vtest_iou2fps_f{fr2.frame_index:06d}_annotated.jpg"
            f2_dets = dets_2fps_by_frame.get(fr2.frame_id, [])
            _draw_annotated_frame(
                Path(fr2.keyframe_path),
                f2_dets,
                out_img2,
                header_text=(
                    f"{detector.model_name} SimpleIOU@2fps | frame={fr2.frame_index} "
                    f"t={fr2.timestamp_sec:.1f}s dets={len(f2_dets)}"
                ),
            )
            iou_saved_samples.append(
                {
                    "frame_id": fr2.frame_id,
                    "frame_index": fr2.frame_index,
                    "timestamp_sec": fr2.timestamp_sec,
                    "annotated_path": str(out_img2.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "detections_count": len(f2_dets),
                }
            )

        report.update(
            {
                "yolo_status": "validated",
                "gemini_vision_status": gemini_status,
                "runtime_sec": runtime_sec,
                "pipeline_metrics": result.run.pipeline_metrics,
                "frames_processed": len(result.frames),
                "detections_total": len(result.detections),
                "high_conf_detections": sum(1 for d in result.detections if d.confidence_tier == "high"),
                "low_conf_detections": sum(
                    1 for d in result.detections if d.confidence_tier == "low_confidence_candidate"
                ),
                "tracks": track_summary,
                "sample_annotated_frames": saved_samples,
                "detections": per_frame_detections,
                "vlm_analyses": vlm_records,
                "default_2fps_simple_iou_comparison": {
                    "runtime_sec": runtime_2fps,
                    "pipeline_metrics": result_2fps.run.pipeline_metrics,
                    "frames_processed": len(result_2fps.frames),
                    "detections_total": len(result_2fps.detections),
                    "high_conf_detections": sum(
                        1 for d in result_2fps.detections if d.confidence_tier == "high"
                    ),
                    "low_conf_detections": sum(
                        1
                        for d in result_2fps.detections
                        if d.confidence_tier == "low_confidence_candidate"
                    ),
                    "tracks_count": len(result_2fps.track_histories),
                    "sample_annotated_frames": iou_saved_samples,
                },
            }
        )
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description="SKYTRACE perception validation runner.")
    parser.add_argument(
        "--mode",
        choices=("deterministic", "real", "both"),
        default="both",
        help="Validation mode to execute.",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=0.6,
        help="Sampling FPS for real video validation.",
    )
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    if args.mode in ("deterministic", "both"):
        det_res = run_deterministic_visual_demo(samples_dir=out_dir / "perception_samples")
        summary["deterministic_visual_demo"] = det_res
        print(
            f"[deterministic] model={det_res['detector_model']} frames={det_res['frames_processed']} "
            f"dets={det_res['detections_count']} tracks={det_res['tracks_count']} "
            f"vlm_fallback={det_res['vlm_fallback_count']}"
        )

    if args.mode in ("real", "both"):
        real_res = run_real_perception_audit(
            target_fps=args.target_fps,
            samples_dir=out_dir / "perception_samples",
        )
        summary["real_perception_audit"] = real_res
        print(
            f"[real] yolo_status={real_res.get('yolo_status')} "
            f"gemini_status={real_res.get('gemini_vision_status')} "
            f"frames={real_res.get('frames_processed', 0)} "
            f"dets={real_res.get('detections_total', 0)}"
        )

    out_json = out_dir / "real_perception_validation.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved audit report: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
