"""Modular Ultralytics YOLO object detector with CPU default and safe parsing."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional, Union

import cv2
import numpy as np

from backend.app.config import PROJECT_ROOT
from backend.app.schemas import ConfidenceTier, Detection

SECURITY_RELEVANT_CLASSES: frozenset[str] = frozenset(
    {
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "truck",
        "backpack",
        "suitcase",
        "handbag",
    }
)


class PerceptionError(Exception):
    """Base exception for perception module errors."""


class DetectorLoadError(PerceptionError):
    """Raised when YOLO model weights or runtime fail to initialize."""


class DetectorInferenceError(PerceptionError):
    """Raised when object detection or tracking inference fails."""


def compute_bbox_descriptor(
    image_bgr: Optional[np.ndarray],
    x1_px: int,
    y1_px: int,
    x2_px: int,
    y2_px: int,
) -> Optional[list[float]]:
    """Compute a lightweight non-biometric HSV + geometry descriptor for a crop."""
    if image_bgr is None or image_bgr.size == 0:
        return None
    h_img, w_img = image_bgr.shape[:2]
    x1_c = max(0, min(w_img - 1, x1_px))
    y1_c = max(0, min(h_img - 1, y1_px))
    x2_c = max(x1_c + 1, min(w_img, x2_px))
    y2_c = max(y1_c + 1, min(h_img, y2_px))
    crop = image_bgr[y1_c:y2_c, x1_c:x2_c]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue_hist = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten().astype(float)
    sat_hist = cv2.calcHist([hsv], [1], None, [4], [0, 256]).flatten().astype(float)
    hist = np.concatenate([hue_hist, sat_hist])
    norm = float(np.linalg.norm(hist))
    if norm > 0.0:
        hist = hist / norm

    box_w = float(x2_c - x1_c)
    box_h = float(y2_c - y1_c)
    aspect_norm = min(box_w / max(box_h, 1.0), 4.0) / 4.0
    area_ratio = (box_w * box_h) / max(float(w_img * h_img), 1.0)
    vec = list(hist) + [aspect_norm, area_ratio]
    return [round(float(v), 4) for v in vec]


def _to_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)


def parse_yolo_results(
    results: Any,
    frame_id: str,
    run_id: str,
    image_shape: tuple[int, int],
    *,
    conf_threshold: float = 0.45,
    low_conf_threshold: float = 0.25,
    target_classes: Optional[set[str]] = None,
    image_bgr: Optional[np.ndarray] = None,
) -> list[Detection]:
    """Convert Ultralytics-style prediction/tracking results into validated Detection models."""
    img_h, img_w = image_shape
    if img_h <= 0 or img_w <= 0:
        raise ValueError("image_shape dimensions must be > 0")

    allowed = target_classes if target_classes is not None else set(SECURITY_RELEVANT_CLASSES)
    detections: list[Detection] = []

    result_list = results if isinstance(results, (list, tuple)) else [results]
    det_counter = 0

    for result in result_list:
        if result is None:
            continue
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue

        names = getattr(result, "names", {}) or {}
        xyxy_list = _to_list(getattr(boxes, "xyxy", None))
        conf_list = _to_list(getattr(boxes, "conf", None))
        cls_list = _to_list(getattr(boxes, "cls", None))
        id_raw = getattr(boxes, "id", None)
        id_list = _to_list(id_raw) if id_raw is not None else [None] * len(xyxy_list)

        for idx, (coords, conf_val, cls_val) in enumerate(zip(xyxy_list, conf_list, cls_list)):
            conf = float(conf_val)
            if conf < low_conf_threshold:
                continue

            cls_idx = int(cls_val)
            if isinstance(names, dict):
                raw_name = names.get(cls_idx, cls_idx)
            elif isinstance(names, (list, tuple)) and 0 <= cls_idx < len(names):
                raw_name = names[cls_idx]
            else:
                raw_name = cls_idx
            class_name = str(raw_name).strip().lower()
            if allowed and class_name not in allowed:
                continue

            x1_px, y1_px, x2_px, y2_px = [float(c) for c in coords[:4]]
            x1 = max(0.0, min(1.0, x1_px / float(img_w)))
            y1 = max(0.0, min(1.0, y1_px / float(img_h)))
            x2 = max(0.0, min(1.0, x2_px / float(img_w)))
            y2 = max(0.0, min(1.0, y2_px / float(img_h)))
            if x2 <= x1 or y2 <= y1:
                continue

            tracker_raw = id_list[idx] if idx < len(id_list) else None
            tracker_id = int(tracker_raw) if tracker_raw is not None else None
            tier: ConfidenceTier = "high" if conf >= conf_threshold else "low_confidence_candidate"
            descriptor = compute_bbox_descriptor(
                image_bgr,
                int(round(x1_px)),
                int(round(y1_px)),
                int(round(x2_px)),
                int(round(y2_px)),
            )

            detections.append(
                Detection(
                    detection_id=f"{frame_id}_d{det_counter:04d}",
                    frame_id=frame_id,
                    run_id=run_id,
                    tracker_id=tracker_id,
                    class_name=class_name,
                    confidence=round(conf, 4),
                    confidence_tier=tier,
                    x1=round(x1, 6),
                    y1=round(y1, 6),
                    x2=round(x2, 6),
                    y2=round(y2, 6),
                    descriptor=descriptor,
                )
            )
            det_counter += 1

    return detections


class BaseObjectDetector(ABC):
    """Abstract interface for modular object detectors."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable identifier of the detector model."""

    @property
    def supports_native_tracking(self) -> bool:
        return False

    @abstractmethod
    def detect_frame(
        self,
        image_bgr: np.ndarray,
        frame_id: str,
        run_id: str,
    ) -> list[Detection]:
        """Run object detection on a single BGR frame."""

    def track_frame(
        self,
        image_bgr: np.ndarray,
        frame_id: str,
        run_id: str,
    ) -> list[Detection]:
        """Run detection + native tracking if supported, else fall back to detect_frame."""
        return self.detect_frame(image_bgr, frame_id, run_id)

    def reset_tracker(self) -> None:
        """Reset any stateful intra-clip tracking state before a new patrol video."""
        return None


def _prepare_ultralytics_config_dir(config_dir: Optional[Union[Path, str]] = None) -> Path:
    """Ensure YOLO_CONFIG_DIR points to an existing writable directory on Windows."""
    target = (
        Path(config_dir)
        if config_dir is not None
        else (PROJECT_ROOT / "data" / "artifacts" / "ultralytics_cfg")
    )
    target.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(target.resolve()))
    return target


class UltralyticsYOLODetector(BaseObjectDetector):
    """Ultralytics YOLO detector supporting CPU inference and optional ByteTrack."""

    def __init__(
        self,
        *,
        weights_path: str = "yolov8n.pt",
        device: str = "cpu",
        conf_threshold: float = 0.45,
        low_conf_threshold: float = 0.25,
        tracker_config: str = "bytetrack.yaml",
        target_classes: Optional[set[str]] = None,
        ultralytics_config_dir: Optional[Union[Path, str]] = None,
    ) -> None:
        if not (0.0 <= low_conf_threshold <= conf_threshold <= 1.0):
            raise ValueError("Require 0.0 <= low_conf_threshold <= conf_threshold <= 1.0")
        self.weights_path = weights_path
        self.device = device
        self.conf_threshold = conf_threshold
        self.low_conf_threshold = low_conf_threshold
        self.tracker_config = tracker_config
        self.target_classes = target_classes
        self.ultralytics_config_dir = ultralytics_config_dir
        self._model: Any = None
        self._track_model: Any = None

    @property
    def model_name(self) -> str:
        return Path(self.weights_path).name

    @property
    def supports_native_tracking(self) -> bool:
        return True

    def reset_tracker(self) -> None:
        """Reset Ultralytics tracker state so callbacks and track IDs never leak across runs."""
        if self._track_model is not None and getattr(self._track_model, "predictor", None) is not None:
            self._track_model.predictor = None

    def _load_yolo_instance(self) -> Any:
        try:
            _prepare_ultralytics_config_dir(self.ultralytics_config_dir)
            from ultralytics import YOLO  # lazy import after YOLO_CONFIG_DIR setup
        except Exception as exc:
            raise DetectorLoadError(f"Failed to import ultralytics runtime: {exc}") from exc

        weight_candidate = Path(self.weights_path)
        # If explicit filesystem path with directory separators was provided, verify existence upfront
        if len(weight_candidate.parts) > 1 and not weight_candidate.exists():
            raise DetectorLoadError(
                f"YOLO weights file not found at '{weight_candidate}'. "
                "Provide a valid local .pt path or set SKYTRACE_YOLO_WEIGHTS=yolov8n.pt when online."
            )

        try:
            return YOLO(self.weights_path)
        except Exception as exc:
            raise DetectorLoadError(
                f"Unable to load YOLO weights '{self.weights_path}' on device '{self.device}': {exc}. "
                "If offline, place weights locally and set SKYTRACE_YOLO_WEIGHTS."
            ) from exc

    def load(self) -> Any:
        """Lazy-load pristine predict-only YOLO weights cleanly on offline/missing files."""
        if self._model is not None:
            return self._model
        self._model = self._load_yolo_instance()
        return self._model

    def _load_tracker_model(self) -> Any:
        """Lazy-load a dedicated YOLO instance for native tracking so callbacks never mutate predict()."""
        if self._track_model is not None:
            return self._track_model
        # Ensure load() validates weights cleanly too
        self.load()
        self._track_model = self._load_yolo_instance()
        return self._track_model

    def detect_frame(
        self,
        image_bgr: np.ndarray,
        frame_id: str,
        run_id: str,
    ) -> list[Detection]:
        if image_bgr is None or image_bgr.size == 0:
            raise DetectorInferenceError(f"Empty image passed for frame '{frame_id}'")
        model = self.load()
        try:
            results = model.predict(
                source=image_bgr,
                conf=self.low_conf_threshold,
                device=self.device,
                verbose=False,
            )
            return parse_yolo_results(
                results,
                frame_id=frame_id,
                run_id=run_id,
                image_shape=image_bgr.shape[:2],
                conf_threshold=self.conf_threshold,
                low_conf_threshold=self.low_conf_threshold,
                target_classes=self.target_classes,
                image_bgr=image_bgr,
            )
        except DetectorLoadError:
            raise
        except Exception as exc:
            raise DetectorInferenceError(f"YOLO predict failed on '{frame_id}': {exc}") from exc

    def track_frame(
        self,
        image_bgr: np.ndarray,
        frame_id: str,
        run_id: str,
    ) -> list[Detection]:
        if image_bgr is None or image_bgr.size == 0:
            raise DetectorInferenceError(f"Empty image passed for frame '{frame_id}'")
        model = self._load_tracker_model()
        try:
            results = model.track(
                source=image_bgr,
                persist=True,
                tracker=self.tracker_config,
                conf=self.low_conf_threshold,
                device=self.device,
                verbose=False,
            )
            return parse_yolo_results(
                results,
                frame_id=frame_id,
                run_id=run_id,
                image_shape=image_bgr.shape[:2],
                conf_threshold=self.conf_threshold,
                low_conf_threshold=self.low_conf_threshold,
                target_classes=self.target_classes,
                image_bgr=image_bgr,
            )
        except DetectorLoadError:
            raise
        except Exception as exc:
            raise DetectorInferenceError(
                f"YOLO track ({self.tracker_config}) failed on '{frame_id}': {exc}"
            ) from exc


class DeterministicVisualStubDetector(BaseObjectDetector):
    """Offline OpenCV contour-based detector for reproducible visual demos without weights.

    Clearly identified as ``deterministic_cv_stub`` (never pretends to be YOLOv8n). Used
    to exercise OpenCV frame extraction, bounding-box descriptors, SimpleIOUTracker, and
    VLM fallback end-to-end when model weights or internet access are absent.
    """

    def __init__(
        self,
        *,
        class_name: str = "person",
        brightness_threshold: int = 160,
        min_area_ratio: float = 0.005,
        stub_confidence: float = 0.72,
        conf_threshold: float = 0.45,
        low_conf_threshold: float = 0.25,
    ) -> None:
        self.class_name = class_name.strip().lower()
        self.brightness_threshold = brightness_threshold
        self.min_area_ratio = min_area_ratio
        self.stub_confidence = round(float(stub_confidence), 4)
        self.conf_threshold = conf_threshold
        self.low_conf_threshold = low_conf_threshold

    @property
    def model_name(self) -> str:
        return "deterministic_cv_stub"

    def detect_frame(
        self,
        image_bgr: np.ndarray,
        frame_id: str,
        run_id: str,
    ) -> list[Detection]:
        if image_bgr is None or image_bgr.size == 0:
            raise DetectorInferenceError(f"Empty image passed for frame '{frame_id}'")
        if self.stub_confidence < self.low_conf_threshold:
            return []

        h_img, w_img = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, self.brightness_threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        tier: ConfidenceTier = (
            "high" if self.stub_confidence >= self.conf_threshold else "low_confidence_candidate"
        )
        min_pixels = max(4.0, float(h_img * w_img) * self.min_area_ratio)
        detections: list[Detection] = []
        idx = 0
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if float(w * h) < min_pixels:
                continue
            x1_px, y1_px, x2_px, y2_px = x, y, x + w, y + h
            x1 = max(0.0, min(1.0, x1_px / float(w_img)))
            y1 = max(0.0, min(1.0, y1_px / float(h_img)))
            x2 = max(0.0, min(1.0, x2_px / float(w_img)))
            y2 = max(0.0, min(1.0, y2_px / float(h_img)))
            if x2 <= x1 or y2 <= y1:
                continue

            descriptor = compute_bbox_descriptor(image_bgr, x1_px, y1_px, x2_px, y2_px)
            detections.append(
                Detection(
                    detection_id=f"{frame_id}_d{idx:04d}",
                    frame_id=frame_id,
                    run_id=run_id,
                    tracker_id=None,
                    class_name=self.class_name,
                    confidence=self.stub_confidence,
                    confidence_tier=tier,
                    x1=round(x1, 6),
                    y1=round(y1, 6),
                    x2=round(x2, 6),
                    y2=round(y2, 6),
                    descriptor=descriptor,
                )
            )
            idx += 1

        return detections
