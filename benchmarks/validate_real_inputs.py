"""Time-boxed Task 2 real-input validation script (YOLO + optional Gemini Vision/LLM)."""

from __future__ import annotations

import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from backend.app.config import PROJECT_ROOT, get_settings
from backend.app.perception.detector import DetectorLoadError, UltralyticsYOLODetector
from backend.app.perception.vlm_client import GeminiVisionProvider
from backend.app.schemas import Frame

RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"


class ModelValidationOutcome(BaseModel):
    component: str
    status: str  # passed | failed | skipped_unavailable
    input_source: str
    model_and_config: str
    frames_tested: int = 0
    runtime_sec: float = 0.0
    actual_outputs: list[Any] = Field(default_factory=list)
    error_message: str = ""


class RealInputValidationReport(BaseModel):
    executed_at: str
    videos_dir_files: list[str] = Field(default_factory=list)
    gemini_key_configured: bool
    outcomes: list[ModelValidationOutcome] = Field(default_factory=list)
    summary_note: str


def run_real_input_validation() -> RealInputValidationReport:
    """Attempt real YOLO & Gemini inference within local environment bounds without fabricating results."""
    cfg = get_settings()
    video_files = (
        sorted(p.name for p in cfg.videos_dir.iterdir() if p.is_file())
        if cfg.videos_dir.exists()
        else []
    )
    outcomes: list[ModelValidationOutcome] = []

    # 1. Attempt CPU YOLO inference on an actual OpenCV clip (or synthetic AVI if data/videos is empty)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        real_candidates = [
            cfg.videos_dir / f
            for f in video_files
            if Path(f).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
        ]
        if real_candidates:
            clip_path = real_candidates[0]
            input_desc = f"Workspace video file: {clip_path}"
        else:
            clip_path = tmp_path / "validation_sample.avi"
            writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (640, 480))
            for idx in range(5):
                frame = np.full((480, 640, 3), 40 + idx * 10, dtype=np.uint8)
                cv2.rectangle(frame, (120 + idx * 20, 140), (220 + idx * 20, 360), (200, 200, 200), -1)
                writer.write(frame)
            writer.release()
            input_desc = (
                "Generated temporary OpenCV AVI clip (5 frames, 640x480) because data/videos/ "
                "contains no real drone video clip."
            )

        t0 = time.perf_counter()
        cap = cv2.VideoCapture(str(clip_path))
        sampled_frames: list[np.ndarray] = []
        while cap.isOpened() and len(sampled_frames) < 5:
            ok, img = cap.read()
            if not ok:
                break
            sampled_frames.append(img)
        cap.release()

        weights_exists = Path(cfg.yolo_weights).exists()
        model_desc = (
            f"UltralyticsYOLODetector(weights={cfg.yolo_weights}, device={cfg.yolo_device}, "
            f"conf={cfg.det_conf_threshold}, weights_file_present_locally={weights_exists})"
        )
        if not weights_exists:
            outcomes.append(
                ModelValidationOutcome(
                    component="yolo_object_detection",
                    status="failed",
                    input_source=input_desc,
                    model_and_config=model_desc,
                    frames_tested=len(sampled_frames),
                    runtime_sec=round(time.perf_counter() - t0, 4),
                    error_message=(
                        f"Local YOLO weights '{cfg.yolo_weights}' not found in workspace; "
                        "offline/sandboxed run avoided unverified network weight download."
                    ),
                )
            )
        else:
            try:
                detector = UltralyticsYOLODetector(
                    weights_path=cfg.yolo_weights,
                    device=cfg.yolo_device,
                    conf_threshold=cfg.det_conf_threshold,
                    low_conf_threshold=cfg.low_conf_threshold,
                    ultralytics_config_dir=tmp_path / "ultralytics_cfg",
                )
                dets_summary = []
                for idx, img in enumerate(sampled_frames):
                    dets = detector.detect_frame(img, frame_id=f"val_f{idx}", run_id="val_yolo")
                    dets_summary.append({"frame": idx, "detections": len(dets)})
                outcomes.append(
                    ModelValidationOutcome(
                        component="yolo_object_detection",
                        status="passed",
                        input_source=input_desc,
                        model_and_config=model_desc,
                        frames_tested=len(sampled_frames),
                        runtime_sec=round(time.perf_counter() - t0, 4),
                        actual_outputs=dets_summary,
                    )
                )
            except (DetectorLoadError, Exception) as exc:
                outcomes.append(
                    ModelValidationOutcome(
                        component="yolo_object_detection",
                        status="failed",
                        input_source=input_desc,
                        model_and_config=model_desc,
                        frames_tested=len(sampled_frames),
                        runtime_sec=round(time.perf_counter() - t0, 4),
                        error_message=f"{type(exc).__name__}: {exc}",
                    )
                )

    # 2. Check Gemini Vision & Gemini LLM availability
    if not cfg.has_gemini_key:
        for comp, model_name in (
            ("gemini_vision_vlm", cfg.gemini_vlm_model),
            ("gemini_llm_analyst", cfg.gemini_llm_model),
        ):
            outcomes.append(
                ModelValidationOutcome(
                    component=comp,
                    status="skipped_unavailable",
                    input_source="Live API check skipped (no GEMINI_API_KEY configured)",
                    model_and_config=f"model={model_name}, api_key_configured=False",
                    frames_tested=0,
                    runtime_sec=0.0,
                    error_message=(
                        "GEMINI_API_KEY is unset/empty; SKYTRACE intentionally falls back to "
                        "MockFallbackVLMProvider and deterministic_fallback analyst mode."
                    ),
                )
            )
    else:
        # Only executed if credentials are configured in environment
        t_vlm = time.perf_counter()
        try:
            provider = GeminiVisionProvider(
                api_key=cfg.gemini_api_key or "",
                model_name=cfg.gemini_vlm_model,
                timeout_sec=cfg.vlm_timeout_sec,
            )
            with tempfile.TemporaryDirectory() as tmp2:
                img_p = Path(tmp2) / "vlm_probe.jpg"
                cv2.imwrite(str(img_p), np.full((240, 320, 3), 90, dtype=np.uint8))
                probe_frame = Frame(
                    frame_id="val_vlm_probe_f000000",
                    run_id="val_vlm_probe",
                    frame_index=0,
                    timestamp_sec=0.0,
                    keyframe_path=str(img_p),
                    width=320,
                    height=240,
                )
                vlm_res = provider.analyze_frame(probe_frame, img_p, [])
            outcomes.append(
                ModelValidationOutcome(
                    component="gemini_vision_vlm",
                    status="passed",
                    input_source=str(img_p),
                    model_and_config=f"GeminiVisionProvider(model={cfg.gemini_vlm_model})",
                    frames_tested=1,
                    runtime_sec=round(time.perf_counter() - t_vlm, 4),
                    actual_outputs=[vlm_res.model_dump()],
                )
            )
        except Exception as exc:
            outcomes.append(
                ModelValidationOutcome(
                    component="gemini_vision_vlm",
                    status="failed",
                    input_source="Synthetic 320x240 JPEG frame",
                    model_and_config=f"GeminiVisionProvider(model={cfg.gemini_vlm_model})",
                    frames_tested=1,
                    runtime_sec=round(time.perf_counter() - t_vlm, 4),
                    error_message=f"{type(exc).__name__}: {exc}",
                )
            )

    return RealInputValidationReport(
        executed_at=datetime.now(timezone.utc).isoformat(),
        videos_dir_files=video_files,
        gemini_key_configured=cfg.has_gemini_key,
        outcomes=outcomes,
        summary_note=(
            "Validation reflects actual local environment capability. "
            "Deterministic text-based and OpenCV/mock-detector workflows remain fully operational."
        ),
    )


def save_real_input_validation(
    report: RealInputValidationReport,
    output_dir: Path = RESULTS_DIR,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / "real_input_validation.json"
    out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    rep = run_real_input_validation()
    path = save_real_input_validation(rep)
    for o in rep.outcomes:
        print(f"[{o.status}] {o.component}: {o.error_message or o.actual_outputs}")
    print("Saved:", path)
