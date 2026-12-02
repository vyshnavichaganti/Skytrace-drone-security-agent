"""Adapters converting visual perception outputs into UnifiedObservation records."""

from __future__ import annotations

from typing import Optional

from backend.app.schemas import (
    Detection,
    Frame,
    NormalizedBBox,
    UnifiedObservation,
    VLMAnalysisRecord,
)


def detection_to_unified_observation(
    frame: Frame,
    detection: Detection,
    *,
    vlm_record: Optional[VLMAnalysisRecord] = None,
    zone_id: Optional[str] = None,
) -> UnifiedObservation:
    """Convert a visual YOLO Detection (and optional VLM context) into a UnifiedObservation."""
    attributes: dict[str, object] = {
        "confidence_tier": detection.confidence_tier,
        "telemetry_quality": frame.telemetry_quality,
    }
    uncertainty_notes: list[str] = []

    if detection.confidence_tier == "low_confidence_candidate":
        uncertainty_notes.append(
            f"Low-confidence visual detection ({detection.confidence:.2f}); treat as candidate only."
        )
    if detection.tracker_id is not None:
        attributes["identity_scope"] = "intra_clip_tracker"
    else:
        uncertainty_notes.append("No continuous tracker_id attached to visual detection.")

    description = (
        f"Visual detection of '{detection.class_name}' "
        f"(confidence={detection.confidence:.2f}, tier={detection.confidence_tier})."
    )
    if vlm_record is not None:
        if vlm_record.scene_summary:
            description = vlm_record.scene_summary
        if vlm_record.salient_attributes:
            attributes["vlm_salient_attributes"] = list(vlm_record.salient_attributes)
        if vlm_record.observed_activity:
            attributes["observed_activity"] = vlm_record.observed_activity
        if vlm_record.zone_context:
            attributes["vlm_zone_context"] = vlm_record.zone_context
        if vlm_record.relevant_events:
            attributes["vlm_relevant_events"] = list(vlm_record.relevant_events)
        uncertainty_notes.extend(vlm_record.uncertainty_notes)

    return UnifiedObservation(
        observation_id=f"obs_{detection.detection_id}",
        run_id=frame.run_id,
        frame_id=frame.frame_id,
        timestamp_sec=frame.timestamp_sec,
        source_type="visual",
        object_label=detection.class_name.strip().lower(),
        attributes=attributes,
        color=None,
        vehicle_make_model=None,
        bbox=NormalizedBBox(
            x1=detection.x1,
            y1=detection.y1,
            x2=detection.x2,
            y2=detection.y2,
        ),
        confidence=detection.confidence,
        confidence_tier=detection.confidence_tier,
        tracker_id=detection.tracker_id,
        detection_id=detection.detection_id,
        description=description,
        zone_id=zone_id or detection.zone_id,
        uncertainty_notes=list(dict.fromkeys(uncertainty_notes)),
        descriptor=detection.descriptor,
    )


def visual_to_unified_observations(
    frames: list[Frame],
    detections_by_frame: dict[str, list[Detection]],
    vlm_by_frame: Optional[dict[str, VLMAnalysisRecord]] = None,
) -> list[UnifiedObservation]:
    """Convert frame-indexed visual detections into UnifiedObservation models."""
    vlm_map = vlm_by_frame or {}
    observations: list[UnifiedObservation] = []
    for frame in sorted(frames, key=lambda f: f.frame_index):
        vlm_rec = vlm_map.get(frame.frame_id)
        for det in detections_by_frame.get(frame.frame_id, []):
            observations.append(
                detection_to_unified_observation(frame, det, vlm_record=vlm_rec)
            )
    return observations
