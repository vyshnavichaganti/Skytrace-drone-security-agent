"""Intra-clip multi-object tracking and track history management."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from pydantic import BaseModel, Field

from backend.app.schemas import Detection, Frame, ObjectTrack


def compute_iou(a: Detection, b: Detection) -> float:
    """Compute Intersection-over-Union between two normalized bounding boxes."""
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


class TrackObservation(BaseModel):
    """Single timestamped detection observation belonging to an intra-clip track."""

    frame_id: str
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    detection_id: str
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    x1: float
    y1: float
    x2: float
    y2: float


class TrackHistory(BaseModel):
    """Aggregated intra-clip track summary plus full observation timeline."""

    track: ObjectTrack
    observations: list[TrackObservation] = Field(default_factory=list)
    source_frame_ids: list[str] = Field(default_factory=list)


@dataclass
class _ActiveTrackState:
    tracker_id: int
    class_name: str
    last_detection: Detection
    last_step_index: int


class SimpleIOUTracker:
    """Deterministic run-scoped IoU tracker used when native ByteTrack IDs are absent."""

    def __init__(
        self,
        *,
        iou_threshold: float = 0.30,
        max_lost_steps: int = 3,
    ) -> None:
        if not (0.0 < iou_threshold <= 1.0):
            raise ValueError("iou_threshold must be in (0.0, 1.0]")
        if max_lost_steps < 0:
            raise ValueError("max_lost_steps must be >= 0")

        self.iou_threshold = iou_threshold
        self.max_lost_steps = max_lost_steps
        self._next_id = 1
        self._step = 0
        self._tracks: dict[int, _ActiveTrackState] = {}

    def update(self, detections: list[Detection]) -> list[Detection]:
        """Assign run-scoped tracker_id values across consecutive frame steps."""
        self._step += 1

        # Expire stale tracks beyond occlusion/gap tolerance
        expired = [
            tid
            for tid, state in self._tracks.items()
            if (self._step - state.last_step_index) > (self.max_lost_steps + 1)
        ]
        for tid in expired:
            del self._tracks[tid]

        if not detections:
            return []

        # Register any detections with native tracker_id first so _next_id never collides in this step
        assigned_ids: dict[int, int] = {}
        reserved_tids: set[int] = set()
        for det_idx, det in enumerate(detections):
            if det.tracker_id is not None:
                tid = det.tracker_id
                reserved_tids.add(tid)
                self._tracks[tid] = _ActiveTrackState(
                    tracker_id=tid,
                    class_name=det.class_name,
                    last_detection=det,
                    last_step_index=self._step,
                )
                self._next_id = max(self._next_id, tid + 1)

        # Greedy best-IoU matching constrained to identical class_name for untracked detections
        candidate_pairs: list[tuple[float, int, int]] = []
        for det_idx, det in enumerate(detections):
            if det.tracker_id is not None:
                continue
            for tid, state in self._tracks.items():
                if tid in reserved_tids or state.class_name != det.class_name:
                    continue
                iou = compute_iou(det, state.last_detection)
                if iou >= self.iou_threshold:
                    candidate_pairs.append((iou, det_idx, tid))

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        matched_dets: set[int] = set()
        matched_tids: set[int] = set()

        for _, det_idx, tid in candidate_pairs:
            if det_idx in matched_dets or tid in matched_tids:
                continue
            matched_dets.add(det_idx)
            matched_tids.add(tid)
            assigned_ids[det_idx] = tid
            self._tracks[tid].last_detection = detections[det_idx]
            self._tracks[tid].last_step_index = self._step

        updated: list[Detection] = []
        for det_idx, det in enumerate(detections):
            if det.tracker_id is not None:
                updated.append(det)
                continue

            tid = assigned_ids.get(det_idx)
            if tid is None:
                while self._next_id in reserved_tids or self._next_id in self._tracks:
                    self._next_id += 1
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _ActiveTrackState(
                    tracker_id=tid,
                    class_name=det.class_name,
                    last_detection=det,
                    last_step_index=self._step,
                )
            updated.append(det.model_copy(update={"tracker_id": tid}))

        return updated


@dataclass
class _TrackAccumulator:
    tracker_id: int
    class_name: str
    observations: list[TrackObservation] = field(default_factory=list)
    step_indices: list[int] = field(default_factory=list)


class IntraClipTrackManager:
    """Builds run-scoped ObjectTrack summaries and detects tracking gaps cleanly."""

    def __init__(
        self,
        run_id: str,
        *,
        iou_threshold: float = 0.30,
        max_lost_steps: int = 3,
    ) -> None:
        self.run_id = run_id
        self._iou_tracker = SimpleIOUTracker(
            iou_threshold=iou_threshold,
            max_lost_steps=max_lost_steps,
        )
        self._step_counter = 0
        self._accumulators: dict[int, _TrackAccumulator] = {}

    def process_frame(
        self,
        frame: Frame,
        detections: list[Detection],
    ) -> list[Detection]:
        """Update track history for one frame and return detections with run-scoped tracker_id."""
        if frame.run_id != self.run_id:
            raise ValueError(f"Frame run_id '{frame.run_id}' does not match tracker '{self.run_id}'")

        self._step_counter += 1
        tracked_detections = self._iou_tracker.update(detections)

        for det in tracked_detections:
            if det.tracker_id is None:
                continue
            acc = self._accumulators.get(det.tracker_id)
            if acc is None:
                acc = _TrackAccumulator(tracker_id=det.tracker_id, class_name=det.class_name)
                self._accumulators[det.tracker_id] = acc

            acc.step_indices.append(self._step_counter)
            acc.observations.append(
                TrackObservation(
                    frame_id=frame.frame_id,
                    frame_index=frame.frame_index,
                    timestamp_sec=frame.timestamp_sec,
                    detection_id=det.detection_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    x1=det.x1,
                    y1=det.y1,
                    x2=det.x2,
                    y2=det.y2,
                )
            )

        return tracked_detections

    def build_track_histories(self) -> list[TrackHistory]:
        """Finalize ObjectTrack models with gap counts and continuity scores."""
        histories: list[TrackHistory] = []
        for tid in sorted(self._accumulators.keys()):
            acc = self._accumulators[tid]
            obs = sorted(acc.observations, key=lambda o: o.timestamp_sec)
            steps = sorted(set(acc.step_indices))
            gap_count = sum(1 for a, b in zip(steps, steps[1:]) if (b - a) > 1)
            expected_steps = (steps[-1] - steps[0] + 1) if steps else 1
            continuity = round(min(1.0, len(steps) / max(1, expected_steps)), 4)

            track = ObjectTrack(
                run_id=self.run_id,
                tracker_id=tid,
                identity_scope="intra_clip_tracker",
                class_name=acc.class_name,
                first_ts_sec=obs[0].timestamp_sec,
                last_ts_sec=obs[-1].timestamp_sec,
                frame_count=len(dict.fromkeys(o.frame_id for o in obs)),
                gap_count=gap_count,
                continuity_score=continuity,
            )
            histories.append(
                TrackHistory(
                    track=track,
                    observations=obs,
                    source_frame_ids=list(dict.fromkeys(o.frame_id for o in obs)),
                )
            )
        return histories
