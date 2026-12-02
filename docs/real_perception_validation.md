# SKYTRACE — Perception System Audit & Real-Input Validation

## 1. Purpose, Scope & Audit Rules

This document records the technical code audit and empirical validation of SKYTRACE's perception stack:
- OpenCV video frame extraction ([video_ingest.py](file:///c:/Users/vyshn/SKYTRACE/backend/app/perception/video_ingest.py))
- YOLOv8n loading, detection outputs, and confidence tiering ([detector.py](file:///c:/Users/vyshn/SKYTRACE/backend/app/perception/detector.py))
- ByteTrack / `SimpleIOUTracker` intra-clip tracking ([tracker.py](file:///c:/Users/vyshn/SKYTRACE/backend/app/perception/tracker.py))
- Gemini Vision integration, structured outputs, and deterministic fallback ([vlm_client.py](file:///c:/Users/vyshn/SKYTRACE/backend/app/perception/vlm_client.py))
- End-to-end visual orchestration and adapter ([pipeline.py](file:///c:/Users/vyshn/SKYTRACE/backend/app/perception/pipeline.py), [unified.py](file:///c:/Users/vyshn/SKYTRACE/backend/app/perception/unified.py))

All claims strictly separate:
1. **Verified real inference**: OpenCV decoding, `yolov8n.pt` (CPU), ByteTrack, and `SimpleIOUTracker` executed on `data/videos/vtest_25s.avi` inside an isolated temporary database (`data/skytrace.db` untouched).
2. **Offline deterministic paths**: Reproducible scenario seeding (`scripts/seed_demo.py`) and offline OpenCV contour stub pipeline (`DeterministicVisualStubDetector` in `scripts/validate_perception.py --mode deterministic`) requiring zero model downloads or API keys.
3. **Not validated (live Gemini Vision)**: `GEMINI_API_KEY` is unset (no `.env`, unset in environment) and sandboxed execution has no network access; live `gemini-2.5-flash` responses, hallucinations, and unsupported claims are **not validated** and are never fabricated.

---

## 2. Perception Architecture & Code Audit Findings

Inspection and execution uncovered five real defects in the perception stack, all of which were fixed and verified:

| Audited Component | Finding / Defect Discovered | Fix Applied |
|---|---|---|
| **Predict vs. Track Isolation** (`UltralyticsYOLODetector`) | Calling `model.track()` on an Ultralytics `YOLO` instance attaches `on_predict_postprocess_end` permanently to `model.callbacks`. Subsequent `detect_frame()` (`model.predict()`) calls on the same detector still executed ByteTrack suppression (`177` instead of `426` detections) and raised `TypeError: 'NoneType' object is not subscriptable` if `predictor.trackers` was cleared. | Isolated pristine `self._model` (predict-only) from `self._track_model` (`model.track()`), with `reset_tracker()` resetting `self._track_model.predictor = None` between patrol runs. |
| **Low-FPS ByteTrack Suppression** (`run_perception_pipeline`) | Default `use_native_tracking=True` ran Ultralytics ByteTrack even at subsampled keyframes (`0.6 fps` / `2.0 fps`), silently dropping `39.4%`–`80%` of moving YOLO detections before persistence. | Changed `use_native_tracking: Optional[bool] = None` to auto-enable native ByteTrack only when `resolved_fps >= 5.0`, defaulting `0.6–2.0 fps` sampling to `detect_frame()` + `SimpleIOUTracker`. |
| **Mixed Native/IoU Tracker Collision** (`SimpleIOUTracker.update`) | Detections with `tracker_id=None` appearing earlier in a frame's list than a detection carrying native `tracker_id=k` could allocate `self._next_id = k`, assigning duplicate IDs in the same frame. | Pre-register native `tracker_id` entries into `reserved_tids` and advance `self._next_id` before matching/allocating `None` detections. |
| **Gemini Client Timeout, MIME & Schema** (`GeminiVisionProvider`) | `self.timeout_sec` was stored on `GeminiVisionProvider` but never passed to `genai.Client`; image uploads hardcoded `image/jpeg`; prompt/schema lacked explicit `zone_context` and `relevant_events` fields; and [validate_real_inputs.py](file:///c:/Users/vyshn/SKYTRACE/benchmarks/validate_real_inputs.py) called `analyze_frame(img_p, context_hint=...)` with an invalid signature. | Wired `types.HttpOptions(timeout=timeout_ms)` on `genai.Client`, inferred MIME type (`.jpg`/`.png`/`.webp`), added optional `zone_context` and `relevant_events` to `_VLMJsonPayload`/`VLMAnalysisRecord`/`attributes_json`, and fixed `validate_real_inputs.py`. |
| **Class-Name Lookup Hardening** (`parse_yolo_results`) | Indexed `result.names` using `.get(...)`, which assumes `dict` and raises `AttributeError` if a custom wrapper supplies a `list`/`tuple`. | Handled `dict`, `list`/`tuple`, and fallback integer labels safely. |

### Error Handling & Deterministic Fallback Audit
- **OpenCV Extraction (`video_ingest.py`)**: Missing files or unsupported extensions raise `UnsupportedVideoError`; invalid headers or zero decoded frames raise `CorruptVideoError`; `PatrolRun.status` transitions cleanly to `"failed"` with `pipeline_metrics["error"]`.
- **YOLO Weight Loading (`detector.py`)**: Bare `YOLO("yolov8n.pt")` in restricted Windows environments raises `PermissionError` accessing `%APPDATA%\Ultralytics\settings.json`; `UltralyticsYOLODetector` sets `YOLO_CONFIG_DIR` to a workspace directory before lazy-importing `ultralytics`. Missing paths or offline weight downloads raise `DetectorLoadError`, and empty image arrays raise `DetectorInferenceError`.
- **Tracking Failure Graceful Degradation (`pipeline.py`)**: If `track_frame()` raises `DetectorInferenceError`, `run_perception_pipeline` falls back to `detect_frame()` + `SimpleIOUTracker`.
- **VLM Fallback & Circuit Breaker (`ResilientVLMClient`, `MockFallbackVLMProvider`)**: Without `GEMINI_API_KEY` (or after `failure_threshold=3` consecutive exceptions), `ResilientVLMClient` records `status="fallback"`, `provider="deterministic_fallback"`, `observed_activity="unverified_without_vlm"`, `ai_interpretations=[]`, `salient_attributes=[]`, `zone_context="unverified_without_vlm"`, and explicit degradation notes without fabricating visual facts.

---

## 3. Offline Reproducible Demo Paths (No Model Download / No API Key)

Two separate deterministic demo paths are verified offline without downloading weights or setting `GEMINI_API_KEY`:

1. **Canonical Scenario Demo (`scripts/seed_demo.py`)** — Simulated text observations + synthetic GPS/battery telemetry:
   - Command: `python scripts/seed_demo.py --reset`
   - Runs `01_night_loiter.yaml`, `02_f150_repeat_entry.yaml`, `03_normal_day.yaml` into `data/demo.db` (`source_type="text"`, `video_origin="synthetic_scenario"`). Explicitly documented as text/telemetry simulation (never claimed as visual detection).
2. **Deterministic Offline Visual Pipeline Demo (`scripts/validate_perception.py --mode deterministic`)**:
   - Generates a synthetic `10`-frame (`2.0 fps`, `640x360`) OpenCV AVI clip with a moving high-contrast target and synthetic telemetry.
   - Runs `run_perception_pipeline` end-to-end inside a temporary SQLite DB using `DeterministicVisualStubDetector` (`model_name="deterministic_cv_stub"`, OpenCV grayscale thresholding + `compute_bbox_descriptor`), `SimpleIOUTracker`, `MockFallbackVLMProvider`, `visual_to_unified_observations`, and `TemporalEventCorrelator`.
   - **Measured output (`1.0621 s`)**: `frames_processed=10`, `detections_count=10`, `tracks_count=1`, `track_continuity_scores=[1.0]`, `vlm_fallback_count=3`, `observations_count=10`, `events_count=1`, `alerts_count=0`, `telemetry_quality="matched"`.
   - Exported sample annotated frames: [det_stub_f000000.jpg](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/det_stub_f000000.jpg), [det_stub_f000005.jpg](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/det_stub_f000005.jpg), [det_stub_f000009.jpg](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/det_stub_f000009.jpg).

---

## 4. Real-Input Validation (YOLOv8n + ByteTrack vs. `SimpleIOUTracker`)

Reproduced via `python scripts/validate_perception.py --mode real` (full artifact JSON: [real_perception_validation.json](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/real_perception_validation.json)).

### Dataset, Permission Status, Models & Configuration
- **Dataset / Video Source**: Local clip [vtest_25s.avi](file:///c:/Users/vyshn/SKYTRACE/data/videos/vtest_25s.avi) (`250` frames @ `10.0 fps`, `25.0 s`, `768x576`), sliced from the official OpenCV Apache-2.0 sample surveillance clip `vtest.avi` (`8,131,690` bytes, `795` frames). Local `.gitignore` excludes `*.avi` and `*.pt` from git commits.
- **Permission & Ground-Truth Constraint**: Public Apache-2.0 sample footage from a fixed elevated exterior camera (not an airborne drone gimbal). **No ground-truth bounding-box or track annotations exist in this repository**, so quantitative mAP, precision, recall, and MOTA are **not** computed or claimed.
- **Installed Models & Versions**:
  - `ultralytics`: `8.4.137` (`yolov8n.pt`, CPU inference)
  - `torch`: `2.13.0`
  - `opencv-python`: `4.10.0.84`
  - `google-genai`: `1.68.0` (`gemini-2.5-flash` configured, **not executed**)
- **Pipeline Configuration**:
  - Confidence thresholds: `SKYTRACE_DET_CONF_THRESHOLD=0.45`, `SKYTRACE_LOW_CONF_THRESHOLD=0.25`
  - VLM budget: `max_vlm_keyframes=6`
  - Pass A (`0.6 fps`, `use_native_tracking=True`): Ultralytics ByteTrack (`bytetrack.yaml`)
  - Pass B (`2.0 fps`, `use_native_tracking=None` auto): Predict-only YOLOv8n + `SimpleIOUTracker` (`iou_threshold=0.30`, `max_lost_steps=3`)

### Quantitative Execution Summary

| Run Configuration | Source Frames Read | Frames Sampled | Dropped Frames | Detections Total (`high` / `low_conf`) | Tracks Created | VLM `ok` / `fallback` | Runtime (CPU) |
|---|---:|---:|---:|---|---:|---|---:|
| **Pass A: ByteTrack @ `0.6 fps`** | `250` | `15` | `0` | `51` (`51` / `0`) | `9` | `0` / `6` | `9.671 s` |
| **Pass B: SimpleIOU @ `2.0 fps`** (`predict`) | `250` | `50` | `0` | `426` (`400` / `26`) | `160` | `0` / `6` | `9.775 s` |

In a direct per-frame diagnostic across the exact `50` frames sampled at `2.0 fps`, raw YOLOv8n `predict()` produced `426` detections while `model.track(..., tracker="bytetrack.yaml")` returned only `258` (`168` / `39.4%` detections dropped by ByteTrack track-initiation suppression).

### Sample Visual Inspection (Manual Review of Saved Annotated Frames)

All annotated sample frames were saved to [perception_samples](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples) and visually inspected:

- **ByteTrack @ `0.6 fps` samples**: [frame 0](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/vtest_f000000_annotated.jpg), [frame 50](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/vtest_f000050_annotated.jpg), [frame 117](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/vtest_f000117_annotated.jpg), [frame 184](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/vtest_f000184_annotated.jpg), [frame 234](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/vtest_f000234_annotated.jpg)
- **`SimpleIOUTracker` @ `2.0 fps` samples**: [frame 0](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/vtest_iou2fps_f000000_annotated.jpg), [frame 50](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/vtest_iou2fps_f000050_annotated.jpg), [frame 125](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/vtest_iou2fps_f000125_annotated.jpg), [frame 235](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/vtest_iou2fps_f000235_annotated.jpg)

#### Successful Detections Observed
- **Pass A (`0.6 fps`, frame 0)**: Correctly boxed all `5` visible security objects: 3 pedestrians (`0.8411`, `0.8390`, `0.7963`), white panel van (`0.7004`), and partially visible upper-right hatchback (`0.6210`).
- **Pass B (`2.0 fps` `predict` + `SimpleIOU`, frames 50, 125, 235)**:
  - Frame 50 (`7` detections): Recovered all `5` unoccluded pedestrians (`conf 0.67–0.86`) plus both parked vehicles (`0.67`, `0.69`), compared to only `1` pedestrian kept by ByteTrack.
  - Frame 125 (`9` detections): Detected `7` pedestrians (`0.65–0.83`) including a small distant walker on the upper-left grass footpath (`0.67`) and both foreground/midground pedestrians.
  - Frame 235 (`10` detections): Detected all `7` visible walking pedestrians (`0.71–0.85`), the pair walking near the top-right drive (`0.74`), and both parked vehicles.

#### Missed, Incorrect, and Edge-Case Detections Observed
1. **Severe ByteTrack False Negatives at `0.6 fps` (Frames 50, 117, 184, 234)**:
   - On `frame=50`, `5` of `6` visible pedestrians were missing from `track_frame()` output (`1` stationary person + `2` parked vehicles reported), even though `predict()` detected `7` objects on that exact frame.
   - On `frame=117`, `6` of `7` visible pedestrians were dropped (`predict=9`, `bytetrack=3`).
   - On `frame=234`, `0` of `7` walking pedestrians were returned (`predict=10`, `bytetrack=2` vehicles only). Because `model.track()` filters `result.boxes` to confirmed ByteTrack tracks whose Kalman state matches across `1.67 s` steps, moving targets disappeared entirely.
2. **ByteTrack ID Swap (`0.6 fps`, `tracker_id=2`)**:
   - At `t=0.0s` (`frame=0`), `tracker_id=2` belonged to an all-black pedestrian walking toward the right edge (`[0.834, 0.417, 0.891, 0.560]`). At `t=18.4s` (`frame=184`), `tracker_id=2` jumped onto a different pedestrian with white sleeve cuffs walking inward (`[0.795, 0.389, 0.854, 0.545]`).
3. **False Positive Pedestrian on Stationary Post (`2.0 fps`, Frame 235)**:
   - Look at upper-left lawn in [vtest_iou2fps_f000235_annotated.jpg](file:///c:/Users/vyshn/SKYTRACE/benchmarks/results/perception_samples/vtest_iou2fps_f000235_annotated.jpg): YOLOv8n predicted `person` (`confidence=0.35`, orange box `id=143`) on a stationary dark sign pedestal/post (`[0.04, 0.19, 0.06, 0.24]`). Because `0.35 < 0.45`, SKYTRACE properly assigned `confidence_tier="low_confidence_candidate"`, preventing downstream alert rules from escalating on low-confidence clutter alone.
4. **Partial-Occlusion False Negative (Frames 50 & 125)**:
   - A dark-jacket pedestrian standing directly behind the central light pole and cyan sign was missed in both `frame=50` and `frame=125` under both tracking configurations.
5. **Class Label Granularity (`truck` vs. Van)**:
   - COCO has no `van` class, so `yolov8n.pt` labeled the parked white European cargo/panel van (`[0.85, 0.08, 0.94, 0.17]`) as `truck` (`conf 0.59–0.77`) across all frames.
6. **SimpleIOU Track Fragmentation (`2.0 fps`)**:
   - While `SimpleIOUTracker` eliminated ByteTrack's `39.4%`–`80%` detection loss, narrow pedestrian boxes (`width ≈ 0.04` normalized) crossing `0.5 s` steps frequently dropped below `iou_threshold=0.30`, fragmenting ~`9` real actors into `160` short track IDs over `25 s`.

---

## 5. Gemini Vision Validation Status & Deterministic Fallback Outputs

- **Live Gemini Vision Status**: **NOT VALIDATED (`not_validated_missing_credentials`)**
- **Reason**: `GEMINI_API_KEY` is unset in the OS environment and `.env` is absent; sandboxed execution also blocks external HTTPS calls to Google Gemini endpoints. Because live `gemini-2.5-flash` inference could not execute on real frames, object attribute accuracy, zone context phrasing, event recognition accuracy, hallucinations, and unsupported claims on live VLM outputs are **not measured** and **not claimed**.
- **Code & Fallback Validation Executed**:
  - Mocked unit validation (`tests/test_milestone4_perception.py`) verifies JSON fence stripping, `_VLMJsonPayload` validation (`visible_objects`, `direct_observations`, `ai_interpretations`, `scene_summary`, `observed_activity`, `salient_attributes`, `zone_context`, `relevant_events`, `uncertainty_notes`), `HttpOptions` timeout wiring, and circuit-breaker transition after consecutive failures.
  - On `vtest_25s.avi` (`6` selected keyframes per run), `ResilientVLMClient` cleanly produced deterministic `MockFallbackVLMProvider` records (`vlm_ok_count=0`, `vlm_fallback_count=6`, `status="fallback"`, `provider="deterministic_fallback"`, `observed_activity="unverified_without_vlm"`, `zone_context="unverified_without_vlm"`, `relevant_events=[]`, `error_message="GEMINI_API_KEY not configured"`), preserving only verified YOLO counts without inventing visual attributes.

---

## 6. Key Failure Cases & System Limitations

1. **Unvalidated Live VLM Semantics**: Without `GEMINI_API_KEY`, real-video `UnifiedObservation` rows contain `color=None`, `vehicle_make_model=None`, `observed_activity="unverified_without_vlm"`, and `zone_context="unverified_without_vlm"`. Cross-patrol vehicle candidate matching on raw video therefore lacks semantic color/make attributes unless Gemini Vision runs live.
2. **Low-FPS ByteTrack vs. SimpleIOU Trade-Off**: Ultralytics ByteTrack drops moving detections severely below `5.0 fps`; `SimpleIOUTracker` preserves every YOLO box at `0.6–2.0 fps` but fragments fast-moving pedestrian tracks because IoU alone drops to `0.0` when small boxes translate across `0.5 s` gaps (adding centroid-distance or optical-flow prediction would reduce fragmentation).
3. **Aerial Altitude & Oblique Geometry Risk**: `yolov8n.pt` is pretrained on MS COCO (predominantly eye-level/oblique views). Top-down or high-altitude UAV imagery (`30m+` nadir) is not validated here and would require drone-specific fine-tuning (e.g., VisDrone) to measure actual recall.
4. **Telemetry Absence on `vtest_25s.avi`**: `vtest_25s.avi` includes no GPS/altitude/heading telemetry log, so `telemetry_quality="missing"` and `zone_id=None` on raw extracted observations.
5. **No Ground-Truth Visual Benchmark**: Because `vtest_25s.avi` has no ground-truth annotations, precision/recall metrics apply only to SKYTRACE's downstream correlation/retrieval benchmarks — not to `yolov8n.pt` real-video accuracy.
