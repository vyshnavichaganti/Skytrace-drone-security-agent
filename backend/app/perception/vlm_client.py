"""Modular Vision-Language Model (VLM) client with Gemini Vision and deterministic fallback."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Union

from pydantic import BaseModel, Field, ValidationError

from backend.app.schemas import Detection, Frame, VLMAnalysisRecord

_VLM_SYSTEM_PROMPT = """You are a drone security vision analyst. Analyze the provided image frame objectively.
Return ONLY valid JSON matching this schema:
{
  "visible_objects": ["object label (e.g. person, white sedan)"],
  "direct_observations": ["strictly observable facts in the image without guessing intent"],
  "ai_interpretations": ["tentative contextual interpretations clearly framed as hypotheses"],
  "scene_summary": "concise 1-2 sentence objective summary",
  "observed_activity": "short phrase describing visible motion/posture or stationary state",
  "salient_attributes": ["non-biometric attributes such as dark_jacket, white_van"],
  "zone_context": "visible spatial/perimeter context in the frame (e.g. paved walkway near building entrance) or unverified",
  "relevant_events": ["security-relevant observable states such as stationary_vehicle or perimeter_approach"],
  "uncertainty_notes": ["limitations such as aerial distance, blur, low light, or single-frame ambiguity"]
}
Rules:
- Never claim physical identity (no names, no license plate guesses unless clearly legible).
- Separate direct observations from AI interpretations.
- Always mention image or single-frame limitations in uncertainty_notes."""


class _VLMJsonPayload(BaseModel):
    visible_objects: list[str] = Field(default_factory=list)
    direct_observations: list[str] = Field(default_factory=list)
    ai_interpretations: list[str] = Field(default_factory=list)
    scene_summary: str = ""
    observed_activity: str = ""
    salient_attributes: list[str] = Field(default_factory=list)
    zone_context: str = ""
    relevant_events: list[str] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)


class VLMServiceError(Exception):
    """Raised when an external VLM provider fails or returns invalid output."""


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def select_representative_frames(
    frames: list[Frame],
    detections_by_frame: dict[str, list[Detection]],
    max_keyframes: int = 6,
) -> list[Frame]:
    """Select representative frames to avoid redundant VLM calls on every frame."""
    if not frames or max_keyframes <= 0:
        return []

    ordered = sorted(frames, key=lambda f: f.frame_index)
    frames_with_dets = [f for f in ordered if detections_by_frame.get(f.frame_id)]

    if not frames_with_dets:
        if len(ordered) <= min(3, max_keyframes):
            return ordered
        indices = [0, len(ordered) // 2, len(ordered) - 1]
        return [ordered[i] for i in dict.fromkeys(indices)][:max_keyframes]

    selected_ids: list[str] = []
    # 1. First frame with detections (entry)
    selected_ids.append(frames_with_dets[0].frame_id)
    # 2. Peak frame (most high-confidence detections, tie-break by max confidence)
    peak_frame = max(
        frames_with_dets,
        key=lambda f: (
            sum(1 for d in detections_by_frame[f.frame_id] if d.confidence_tier == "high"),
            max(d.confidence for d in detections_by_frame[f.frame_id]),
        ),
    )
    if peak_frame.frame_id not in selected_ids:
        selected_ids.append(peak_frame.frame_id)
    # 3. Last frame with detections (exit)
    if frames_with_dets[-1].frame_id not in selected_ids:
        selected_ids.append(frames_with_dets[-1].frame_id)

    # 4. Fill remaining budget evenly across detection-bearing frames
    if len(selected_ids) < max_keyframes and len(frames_with_dets) > len(selected_ids):
        remaining = [f for f in frames_with_dets if f.frame_id not in selected_ids]
        slots = max_keyframes - len(selected_ids)
        step = max(1, len(remaining) // max(1, slots))
        for frame in remaining[::step]:
            if len(selected_ids) >= max_keyframes:
                break
            selected_ids.append(frame.frame_id)

    selected_set = set(selected_ids[:max_keyframes])
    return [f for f in ordered if f.frame_id in selected_set]


class BaseVLMProvider(ABC):
    """Abstract interface for modular Vision-Language Model providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of this VLM provider."""

    @abstractmethod
    def analyze_frame(
        self,
        frame: Frame,
        image_path: Union[Path, str],
        detections: list[Detection],
    ) -> VLMAnalysisRecord:
        """Analyze a representative frame and return a structured VLMAnalysisRecord."""


class MockFallbackVLMProvider(BaseVLMProvider):
    """Deterministic fallback summarizing only verified detector outputs without fabricating visuals."""

    def __init__(self, reason: str = "VLM service unavailable") -> None:
        self.reason = reason

    @property
    def provider_name(self) -> str:
        return "deterministic_fallback"

    def analyze_frame(
        self,
        frame: Frame,
        image_path: Union[Path, str],
        detections: list[Detection],
        *,
        override_reason: Optional[str] = None,
    ) -> VLMAnalysisRecord:
        start = time.perf_counter()
        effective_reason = override_reason or self.reason
        class_counts = Counter(d.class_name for d in detections)
        high_counts = Counter(d.class_name for d in detections if d.confidence_tier == "high")

        if detections:
            visible = [f"{cls} (count={cnt})" for cls, cnt in sorted(class_counts.items())]
            direct = [
                (
                    f"Detector reported {cnt} '{cls}' bounding box(es) "
                    f"({high_counts.get(cls, 0)} high-confidence) at t={frame.timestamp_sec:.2f}s."
                )
                for cls, cnt in sorted(class_counts.items())
            ]
            summary = (
                f"Fallback summary from detector metadata only: {', '.join(visible)} "
                f"observed on frame {frame.frame_id}."
            )
            activity = "unverified_without_vlm"
        else:
            visible = []
            direct = [
                f"No objects exceeded detection threshold at t={frame.timestamp_sec:.2f}s."
            ]
            summary = f"Fallback summary: no detections recorded on frame {frame.frame_id}."
            activity = "none_detected"

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return VLMAnalysisRecord(
            vlm_id=f"vlm_{frame.frame_id}",
            frame_id=frame.frame_id,
            provider=self.provider_name,
            status="fallback",
            scene_summary=summary,
            observed_activity=activity,
            visible_objects=visible,
            direct_observations=direct,
            ai_interpretations=[],
            salient_attributes=[],
            zone_context="unverified_without_vlm",
            relevant_events=[],
            uncertainty_notes=[
                f"VLM analysis bypassed/degraded ({effective_reason}).",
                "Visual appearance details, attire, and scene context cannot be verified without VLM.",
            ],
            latency_ms=latency_ms,
            error_message=effective_reason,
        )


def _guess_image_mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "image/jpeg"


class GeminiVisionProvider(BaseVLMProvider):
    """Gemini Vision API provider using the google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        *,
        model_name: str = "gemini-2.5-flash",
        timeout_sec: float = 10.0,
        client: Any = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("GeminiVisionProvider requires a non-empty api_key")
        self.api_key = api_key.strip()
        self.model_name = model_name
        self.timeout_sec = timeout_sec
        self._client = client

    @property
    def provider_name(self) -> str:
        return self.model_name

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google import genai
            from google.genai import types
        except Exception as exc:
            raise VLMServiceError(f"google-genai SDK import failed: {exc}") from exc
        timeout_ms = max(1000, int(round(self.timeout_sec * 1000.0)))
        self._client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        return self._client

    def analyze_frame(
        self,
        frame: Frame,
        image_path: Union[Path, str],
        detections: list[Detection],
    ) -> VLMAnalysisRecord:
        path = Path(image_path)
        if not path.exists():
            raise VLMServiceError(f"Keyframe image not found: {path}")

        start = time.perf_counter()
        image_bytes = path.read_bytes()
        det_hints = [
            f"{d.class_name}(conf={d.confidence:.2f}, tier={d.confidence_tier}, zone={d.zone_id or 'unspecified'})"
            for d in detections
        ]
        prompt = (
            f"{_VLM_SYSTEM_PROMPT}\n\n"
            f"Frame metadata: frame_id={frame.frame_id}, timestamp_sec={frame.timestamp_sec:.2f}, "
            f"telemetry_quality={frame.telemetry_quality}, detector_hints={det_hints or 'none'}."
        )

        try:
            from google.genai import types

            client = self._get_client()
            image_part = types.Part.from_bytes(
                data=image_bytes,
                mime_type=_guess_image_mime_type(path),
            )
            response = client.models.generate_content(
                model=self.model_name,
                contents=[prompt, image_part],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            raw_text = getattr(response, "text", None) or ""
            payload = _VLMJsonPayload.model_validate_json(_strip_json_fences(raw_text))
        except (ValidationError, json.JSONDecodeError) as exc:
            raise VLMServiceError(f"Gemini returned invalid JSON payload: {exc}") from exc
        except Exception as exc:
            raise VLMServiceError(f"Gemini Vision API call failed: {exc}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return VLMAnalysisRecord(
            vlm_id=f"vlm_{frame.frame_id}",
            frame_id=frame.frame_id,
            provider=self.provider_name,
            status="ok",
            scene_summary=payload.scene_summary,
            observed_activity=payload.observed_activity,
            visible_objects=payload.visible_objects,
            direct_observations=payload.direct_observations,
            ai_interpretations=payload.ai_interpretations,
            salient_attributes=payload.salient_attributes,
            zone_context=payload.zone_context,
            relevant_events=payload.relevant_events,
            uncertainty_notes=payload.uncertainty_notes
            or ["Single-frame aerial observation; verify across temporal sequence."],
            latency_ms=latency_ms,
            error_message=None,
        )


class ResilientVLMClient:
    """Circuit-breaker VLM wrapper that transparently degrades to deterministic fallback."""

    def __init__(
        self,
        primary: Optional[BaseVLMProvider] = None,
        *,
        fallback: Optional[MockFallbackVLMProvider] = None,
        failure_threshold: int = 3,
    ) -> None:
        self.primary = primary
        self.fallback = fallback or MockFallbackVLMProvider(
            reason="GEMINI_API_KEY not configured" if primary is None else "VLM unavailable"
        )
        self.failure_threshold = max(1, failure_threshold)
        self._consecutive_failures = 0
        self._circuit_open = False

    @property
    def is_circuit_open(self) -> bool:
        return self._circuit_open

    def analyze_frame(
        self,
        frame: Frame,
        image_path: Union[Path, str],
        detections: list[Detection],
    ) -> VLMAnalysisRecord:
        if self.primary is None:
            return self.fallback.analyze_frame(
                frame,
                image_path,
                detections,
                override_reason="GEMINI_API_KEY not configured",
            )

        if self._circuit_open:
            return self.fallback.analyze_frame(
                frame,
                image_path,
                detections,
                override_reason="VLM circuit breaker open after repeated failures",
            )

        try:
            record = self.primary.analyze_frame(frame, image_path, detections)
            self._consecutive_failures = 0
            return record
        except Exception as exc:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._circuit_open = True
            return self.fallback.analyze_frame(
                frame,
                image_path,
                detections,
                override_reason=str(exc),
            )
