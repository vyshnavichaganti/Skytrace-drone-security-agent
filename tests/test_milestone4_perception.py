"""Milestone 4 tests: YOLO parsing, intra-clip tracking, VLM fallback, and perception pipeline."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.detector import (
    BaseObjectDetector,
    DetectorLoadError,
    UltralyticsYOLODetector,
    parse_yolo_results,
)
from backend.app.perception.pipeline import run_perception_pipeline
from backend.app.perception.tracker import IntraClipTrackManager, SimpleIOUTracker
from backend.app.perception.vlm_client import (
    BaseVLMProvider,
    GeminiVisionProvider,
    MockFallbackVLMProvider,
    ResilientVLMClient,
    select_representative_frames,
)
from backend.app.schemas import Detection, Frame
from backend.app.telemetry.simulator import generate_simulated_telemetry


def _make_video_with_moving_box(path: Path, *, num_frames: int = 12, fps: float = 4.0) -> Path:
    """Create a synthetic AVI clip with a moving rectangle for end-to-end pipeline testing."""
    w, h = 320, 240
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            img = np.full((h, w, 3), 40, dtype=np.uint8)
            x = 30 + idx * 12
            cv2.rectangle(img, (x, 80), (x + 40, 170), (200, 210, 220), -1)
            writer.write(img)
    finally:
        writer.release()
    return path


class _MockBoxList:
    def __init__(
        self,
        xyxy: list[list[float]],
        conf: list[float],
        cls: list[int],
        track_ids: list[int] | None = None,
    ) -> None:
        self.xyxy = np.array(xyxy, dtype=float)
        self.conf = np.array(conf, dtype=float)
        self.cls = np.array(cls, dtype=float)
        self.id = np.array(track_ids, dtype=float) if track_ids is not None else None

    def __len__(self) -> int:
        return len(self.xyxy)


class _DeterministicTestDetector(BaseObjectDetector):
    """Mock detector returning scripted boxes with an intentional mid-clip detection gap."""

    def __init__(self) -> None:
        self._call_idx = 0

    @property
    def model_name(self) -> str:
        return "mock_yolo_v8n"

    def detect_frame(
        self,
        image_bgr: np.ndarray,
        frame_id: str,
        run_id: str,
    ) -> list[Detection]:
        step = self._call_idx
        self._call_idx += 1

        # Simulate brief 1-frame missed detection at step == 2
        if step == 2:
            return []

        x1 = min(0.75, 0.15 + step * 0.025)
        x2 = x1 + 0.15
        dets = [
            Detection(
                detection_id=f"{frame_id}_d0000",
                frame_id=frame_id,
                run_id=run_id,
                tracker_id=None,
                class_name="person",
                confidence=0.88,
                confidence_tier="high",
                x1=round(x1, 4),
                y1=0.30,
                x2=round(x2, 4),
                y2=0.75,
                descriptor=[0.2, 0.3, 0.5],
            )
        ]
        if step >= 3:
            dets.append(
                Detection(
                    detection_id=f"{frame_id}_d0001",
                    frame_id=frame_id,
                    run_id=run_id,
                    tracker_id=None,
                    class_name="car",
                    confidence=0.36,
                    confidence_tier="low_confidence_candidate",
                    x1=0.55,
                    y1=0.50,
                    x2=0.85,
                    y2=0.82,
                    descriptor=[0.4, 0.4, 0.2],
                )
            )
        return dets


def test_yolo_output_parsing_filtering_and_tiers() -> None:
    image = np.full((200, 400, 3), 120, dtype=np.uint8)
    mock_result = SimpleNamespace(
        names={0: "person", 2: "car", 56: "chair"},
        boxes=_MockBoxList(
            xyxy=[
                [40, 20, 120, 180],     # valid person, high conf
                [200, 50, 360, 160],    # valid car, low_confidence_candidate
                [10, 10, 50, 50],       # chair -> filtered out (not security class)
                [60, 60, 100, 100],     # person below 0.25 -> filtered out
                [150, 100, 150, 140],   # degenerate box x1 == x2 -> skipped
            ],
            conf=[0.89, 0.35, 0.95, 0.18, 0.90],
            cls=[0, 2, 56, 0, 0],
            track_ids=[4, 9, 1, 2, 3],
        ),
    )

    parsed = parse_yolo_results(
        [mock_result],
        frame_id="run1_f000000",
        run_id="run1",
        image_shape=image.shape[:2],
        conf_threshold=0.45,
        low_conf_threshold=0.25,
        image_bgr=image,
    )

    assert len(parsed) == 2
    p, c = parsed[0], parsed[1]
    assert p.class_name == "person"
    assert p.confidence_tier == "high"
    assert p.tracker_id == 4
    assert p.x1 == pytest.approx(0.1) and p.x2 == pytest.approx(0.3)
    assert p.y1 == pytest.approx(0.1) and p.y2 == pytest.approx(0.9)
    assert p.descriptor is not None and len(p.descriptor) == 14

    assert c.class_name == "car"
    assert c.confidence_tier == "low_confidence_candidate"
    assert c.tracker_id == 9


def test_detector_missing_weights_fails_gracefully(tmp_path: Path) -> None:
    detector = UltralyticsYOLODetector(
        weights_path=str(tmp_path / "missing_weights" / "yolov8n.pt"),
        device="cpu",
        ultralytics_config_dir=tmp_path / "ultralytics_cfg",
    )
    with pytest.raises(DetectorLoadError):
        detector.load()


def test_intra_clip_tracking_continuity_gaps_and_run_isolation() -> None:
    mgr_a = IntraClipTrackManager("run_a", iou_threshold=0.30, max_lost_steps=2)
    mgr_b = IntraClipTrackManager("run_b", iou_threshold=0.30, max_lost_steps=2)

    def make_frame(run_id: str, idx: int) -> Frame:
        return Frame(
            frame_id=f"{run_id}_f{idx:06d}",
            run_id=run_id,
            frame_index=idx,
            timestamp_sec=idx * 0.5,
            width=320,
            height=240,
        )

    def make_det(frame_id: str, run_id: str, x1: float) -> Detection:
        return Detection(
            detection_id=f"{frame_id}_d0",
            frame_id=frame_id,
            run_id=run_id,
            class_name="person",
            confidence=0.85,
            x1=x1,
            y1=0.2,
            x2=x1 + 0.2,
            y2=0.8,
        )

    # Step 1: observed
    d0 = mgr_a.process_frame(make_frame("run_a", 0), [make_det("run_a_f000000", "run_a", 0.20)])
    # Step 2: missing detection (gap of 1 step <= max_lost_steps=2)
    mgr_a.process_frame(make_frame("run_a", 1), [])
    # Step 3: re-observed overlapping -> same intra-clip tracker_id, gap_count=1
    d2 = mgr_a.process_frame(make_frame("run_a", 2), [make_det("run_a_f000002", "run_a", 0.23)])

    assert d0[0].tracker_id == d2[0].tracker_id == 1

    # Steps 4, 5, 6, 7: absent for 4 steps (> max_lost_steps=2) -> expired
    for idx in range(3, 7):
        mgr_a.process_frame(make_frame("run_a", idx), [])

    # Step 8: new detection at same spot gets a fresh tracker_id (never assumes old identity)
    d7 = mgr_a.process_frame(make_frame("run_a", 7), [make_det("run_a_f000007", "run_a", 0.22)])
    assert d7[0].tracker_id == 2

    histories = mgr_a.build_track_histories()
    assert len(histories) == 2
    t1 = histories[0].track
    assert t1.identity_scope == "intra_clip_tracker"
    assert t1.frame_count == 2
    assert t1.gap_count == 1
    assert t1.continuity_score == pytest.approx(2.0 / 3.0, abs=0.01)
    assert histories[0].source_frame_ids == ["run_a_f000000", "run_a_f000002"]

    # Separate patrol run starts independent tracker IDs scoped to run_b
    db0 = mgr_b.process_frame(make_frame("run_b", 0), [make_det("run_b_f000000", "run_b", 0.20)])
    assert db0[0].tracker_id == 1


def test_vlm_keyframe_selection_structured_output_and_fallback(tmp_path: Path) -> None:
    frames: list[Frame] = []
    dets_by_frame: dict[str, list[Detection]] = {}
    for i in range(8):
        img_path = tmp_path / f"f{i}.jpg"
        cv2.imwrite(str(img_path), np.zeros((100, 100, 3), dtype=np.uint8))
        fid = f"run_vlm_f{i:06d}"
        frames.append(
            Frame(
                frame_id=fid,
                run_id="run_vlm",
                frame_index=i,
                timestamp_sec=i * 0.5,
                keyframe_path=str(img_path),
                width=100,
                height=100,
            )
        )
        dets_by_frame[fid] = (
            [
                Detection(
                    detection_id=f"{fid}_d0",
                    frame_id=fid,
                    run_id="run_vlm",
                    class_name="person",
                    confidence=0.6 + 0.03 * i,
                    x1=0.2,
                    y1=0.2,
                    x2=0.5,
                    y2=0.8,
                )
            ]
            if i in {1, 3, 4, 5, 6}
            else []
        )

    selected = select_representative_frames(frames, dets_by_frame, max_keyframes=3)
    assert len(selected) == 3
    # Entry (1), Peak/Exit (6), plus intermediate (3/4/5)
    assert selected[0].frame_index == 1
    assert selected[-1].frame_index == 6

    # 1. Gemini provider with mocked google-genai client returning fenced JSON
    class _FakeModels:
        def generate_content(self, **kwargs):  # type: ignore[no-untyped-def]
            return SimpleNamespace(
                text="""```json
                {
                  "visible_objects": ["person"],
                  "direct_observations": ["One person visible near fence line."],
                  "ai_interpretations": ["Person appears stationary looking toward building."],
                  "scene_summary": "A person stands near a perimeter fence.",
                  "observed_activity": "stationary",
                  "salient_attributes": ["dark_jacket"],
                  "uncertainty_notes": ["Single aerial frame; intent unverified."]
                }
                ```"""
            )

    fake_client = SimpleNamespace(models=_FakeModels())
    gemini = GeminiVisionProvider(api_key="dummy-test-key", client=fake_client)
    ok_record = gemini.analyze_frame(selected[0], selected[0].keyframe_path or "", dets_by_frame[selected[0].frame_id])
    assert ok_record.status == "ok"
    assert ok_record.direct_observations == ["One person visible near fence line."]
    assert ok_record.ai_interpretations == ["Person appears stationary looking toward building."]
    assert len(ok_record.uncertainty_notes) >= 1

    # 2. Missing API key fallback never fabricates visual details
    no_key_client = ResilientVLMClient(primary=None)
    fb_no_key = no_key_client.analyze_frame(
        selected[0],
        selected[0].keyframe_path or "",
        dets_by_frame[selected[0].frame_id],
    )
    assert fb_no_key.status == "fallback"
    assert fb_no_key.provider == "deterministic_fallback"
    assert fb_no_key.ai_interpretations == []
    assert fb_no_key.salient_attributes == []
    assert "person" in fb_no_key.scene_summary

    # 3. Failing external VLM trips circuit breaker after threshold
    class _FailingProvider(BaseVLMProvider):
        @property
        def provider_name(self) -> str:
            return "failing_vlm"

        def analyze_frame(self, frame, image_path, detections):  # type: ignore[no-untyped-def]
            raise RuntimeError("HTTP 503 upstream timeout")

    resilient = ResilientVLMClient(primary=_FailingProvider(), failure_threshold=2)
    r1 = resilient.analyze_frame(selected[0], selected[0].keyframe_path or "", [])
    assert r1.status == "fallback" and not resilient.is_circuit_open
    r2 = resilient.analyze_frame(selected[1], selected[1].keyframe_path or "", [])
    assert r2.status == "fallback" and resilient.is_circuit_open
    r3 = resilient.analyze_frame(selected[2], selected[2].keyframe_path or "", [])
    assert r3.status == "fallback"
    assert "circuit breaker open" in (r3.error_message or "").lower()


def test_end_to_end_perception_pipeline_persistence_and_provenance(
    repo: EventMemoryRepository,
    tmp_path: Path,
) -> None:
    video_path = _make_video_with_moving_box(tmp_path / "patrol_m4.avi", num_frames=10, fps=2.0)
    sim_telemetry = generate_simulated_telemetry(
        run_id="run_m4",
        duration_sec=5.0,
        sampling_hz=1.0,
    )

    result = run_perception_pipeline(
        repo=repo,
        run_id="run_m4",
        video_path=video_path,
        artifacts_dir=tmp_path / "artifacts",
        telemetry_samples=sim_telemetry,
        video_origin="observed_video",
        target_fps=2.0,
        detector=_DeterministicTestDetector(),
        vlm_client=ResilientVLMClient(primary=None),
        max_vlm_keyframes=3,
    )

    assert result.run.status == "completed"
    assert result.run.video_origin == "observed_video"
    assert result.run.telemetry_origin == "simulated_telemetry"
    assert len(result.frames) == 10
    assert result.run.pipeline_metrics["detections_count"] == len(result.detections)
    assert result.run.pipeline_metrics["vlm_keyframes_selected"] == 3
    assert result.run.pipeline_metrics["vlm_fallback_count"] == 3

    # Verify DB persistence and frame provenance
    stored_tracks = repo.list_tracks_for_run("run_m4")
    assert len(stored_tracks) == 2  # person (with gap at step 2) + car (low confidence)
    person_track = next(t for t in stored_tracks if t.class_name == "person")
    assert person_track.gap_count == 1
    assert person_track.identity_scope == "intra_clip_tracker"

    stored_vlm = repo.list_vlm_analyses_for_run("run_m4")
    assert len(stored_vlm) == 3
    assert all(v.status == "fallback" for v in stored_vlm)
    frame_ids_set = {f.frame_id for f in result.frames}
    assert all(v.frame_id in frame_ids_set for v in stored_vlm)
    for frame in result.frames:
        dets = repo.list_detections_for_frame(frame.frame_id)
        assert all(d.frame_id == frame.frame_id and d.run_id == "run_m4" for d in dets)


@pytest.mark.skipif(
    not Path("yolov8n.pt").exists(),
    reason="Optional real-model smoke test skipped: yolov8n.pt weights not present locally.",
)
def test_optional_real_yolo_smoke(tmp_path: Path) -> None:
    detector = UltralyticsYOLODetector(
        weights_path="yolov8n.pt",
        device="cpu",
        ultralytics_config_dir=tmp_path / "ultralytics_cfg",
    )
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    dets = detector.detect_frame(blank, frame_id="smoke_f0", run_id="smoke_run")
    assert isinstance(dets, list)

    # Verify track_frame -> reset_tracker -> detect_frame does not crash or leak tracker callbacks
    tracked = detector.track_frame(blank, frame_id="smoke_f1", run_id="smoke_run_t")
    assert isinstance(tracked, list)
    detector.reset_tracker()
    post_reset = detector.detect_frame(blank, frame_id="smoke_f2", run_id="smoke_run_p")
    assert isinstance(post_reset, list)


def test_simple_iou_mixed_native_and_untracked_no_collision() -> None:
    tracker = SimpleIOUTracker(iou_threshold=0.30, max_lost_steps=2)
    det_untracked = Detection(
        detection_id="mix_d0",
        frame_id="mix_f0",
        run_id="mix_run",
        tracker_id=None,
        class_name="person",
        confidence=0.80,
        x1=0.10,
        y1=0.10,
        x2=0.20,
        y2=0.40,
    )
    det_native = Detection(
        detection_id="mix_d1",
        frame_id="mix_f0",
        run_id="mix_run",
        tracker_id=1,
        class_name="car",
        confidence=0.88,
        x1=0.60,
        y1=0.50,
        x2=0.85,
        y2=0.80,
    )
    out = tracker.update([det_untracked, det_native])
    assert len(out) == 2
    assert out[1].tracker_id == 1
    assert out[0].tracker_id == 2
    assert len({d.tracker_id for d in out}) == 2


def test_offline_deterministic_visual_demo_no_weights_or_api_key() -> None:
    from scripts.validate_perception import run_deterministic_visual_demo

    summary = run_deterministic_visual_demo()
    assert summary["requires_model_download"] is False
    assert summary["requires_api_key"] is False
    assert summary["detector_model"] == "deterministic_cv_stub"
    assert summary["tracking_mode"] == "simple_iou"
    assert summary["frames_processed"] == 10
    assert summary["detections_count"] == 10
    assert summary["tracks_count"] == 1
    assert summary["track_continuity_scores"] == [1.0]
    assert summary["vlm_fallback_count"] == 3
    assert summary["events_count"] == 1


def test_gemini_structured_zone_context_timeout_and_low_fps_tracker_auto_mode(
    repo: EventMemoryRepository,
    tmp_path: Path,
) -> None:
    img_png = tmp_path / "kf_zone.png"
    cv2.imwrite(str(img_png), np.full((120, 160, 3), 85, dtype=np.uint8))
    frame = Frame(
        frame_id="vlm_zone_f0",
        run_id="vlm_zone_run",
        frame_index=0,
        timestamp_sec=1.5,
        keyframe_path=str(img_png),
        width=160,
        height=120,
    )

    # Mocked Gemini client captures mime_type and parses zone_context & relevant_events
    captured: dict[str, object] = {}

    class _FakeModels:
        def generate_content(self, **kwargs):  # type: ignore[no-untyped-def]
            captured.update(kwargs)
            return SimpleNamespace(
                text=(
                    '{"visible_objects":["person"],'
                    '"direct_observations":["Person visible on walkway."],'
                    '"ai_interpretations":["Appears stationary."],'
                    '"scene_summary":"One person stands on a walkway near gate alpha.",'
                    '"observed_activity":"stationary",'
                    '"salient_attributes":["dark_jacket"],'
                    '"zone_context":"walkway adjacent to building entrance",'
                    '"relevant_events":["pedestrian_presence"],'
                    '"uncertainty_notes":["Single-frame limitation."]}'
                )
            )

    provider = GeminiVisionProvider(
        api_key="dummy-key",
        timeout_sec=7.5,
        client=SimpleNamespace(models=_FakeModels()),
    )
    rec = provider.analyze_frame(frame, img_png, [])
    assert rec.status == "ok"
    assert rec.zone_context == "walkway adjacent to building entrance"
    assert rec.relevant_events == ["pedestrian_presence"]
    # Verify real HttpOptions timeout wiring when initializing real genai.Client
    real_provider = GeminiVisionProvider(api_key="dummy-key", timeout_sec=7.5)
    real_client = real_provider._get_client()
    assert getattr(real_client._api_client._http_options, "timeout", None) == 7500

    # Verify fallback populates explicit unverified zone_context cleanly
    fb = MockFallbackVLMProvider(reason="no key").analyze_frame(frame, img_png, [])
    assert fb.zone_context == "unverified_without_vlm"
    assert fb.relevant_events == []

    # Verify low-FPS (< 5.0 fps) auto mode prefers detect_frame over native track_frame
    class _CountingDetector(BaseObjectDetector):
        def __init__(self) -> None:
            self.detect_calls = 0
            self.track_calls = 0

        @property
        def model_name(self) -> str:
            return "counting_det"

        @property
        def supports_native_tracking(self) -> bool:
            return True

        def detect_frame(self, image_bgr, frame_id, run_id):  # type: ignore[no-untyped-def]
            self.detect_calls += 1
            return []

        def track_frame(self, image_bgr, frame_id, run_id):  # type: ignore[no-untyped-def]
            self.track_calls += 1
            return []

    vid = _make_video_with_moving_box(tmp_path / "low_fps.avi", num_frames=4, fps=2.0)
    det_auto = _CountingDetector()
    res_auto = run_perception_pipeline(
        repo=repo,
        run_id="run_auto_low_fps",
        video_path=vid,
        artifacts_dir=tmp_path / "art_auto",
        target_fps=2.0,
        detector=det_auto,
        vlm_client=ResilientVLMClient(primary=None),
    )
    assert det_auto.detect_calls == 4
    assert det_auto.track_calls == 0
    assert res_auto.run.pipeline_metrics["tracking_mode"] == "simple_iou"
