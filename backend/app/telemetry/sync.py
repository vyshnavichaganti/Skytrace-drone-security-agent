"""Binary-search timestamp synchronization between video frames and drone telemetry."""

from __future__ import annotations

import bisect
import math
from typing import Optional

from pydantic import BaseModel, Field

from backend.app.schemas import TelemetryQuality, TelemetrySample


class SyncedTelemetry(BaseModel):
    """Result of aligning a frame timestamp against telemetry samples."""

    frame_timestamp_sec: float = Field(ge=0.0)
    telemetry_quality: TelemetryQuality
    nearest_sample_id: Optional[int] = None
    sample_timestamp_sec: Optional[float] = Field(default=None, ge=0.0)
    sync_delta_sec: Optional[float] = Field(default=None, ge=0.0)
    sample: Optional[TelemetrySample] = None


def _lerp(a: Optional[float], b: Optional[float], alpha: float) -> Optional[float]:
    if a is None or b is None:
        return None
    return a + alpha * (b - a)


def _lerp_heading(a: Optional[float], b: Optional[float], alpha: float) -> Optional[float]:
    """Shortest-arc linear interpolation for headings in [0, 360]."""
    if a is None or b is None:
        return None
    delta = ((b - a + 540.0) % 360.0) - 180.0
    return round((a + alpha * delta + 360.0) % 360.0, 2)


class TelemetrySynchronizer:
    """Aligns frame timestamps to sorted TelemetrySample records via binary search."""

    def __init__(
        self,
        samples: list[TelemetrySample],
        *,
        exact_match_tolerance_sec: float = 0.5,
        max_sync_delta_sec: float = 2.0,
        stale_tolerance_sec: Optional[float] = None,
    ) -> None:
        if exact_match_tolerance_sec < 0.0:
            raise ValueError("exact_match_tolerance_sec must be >= 0.0")
        if max_sync_delta_sec < exact_match_tolerance_sec:
            raise ValueError("max_sync_delta_sec must be >= exact_match_tolerance_sec")
        if stale_tolerance_sec is not None and stale_tolerance_sec < max_sync_delta_sec:
            raise ValueError("stale_tolerance_sec must be >= max_sync_delta_sec")

        self.exact_match_tolerance_sec = exact_match_tolerance_sec
        self.max_sync_delta_sec = max_sync_delta_sec
        self.stale_tolerance_sec = stale_tolerance_sec
        self._samples = sorted(samples, key=lambda s: s.timestamp_sec)
        self._timestamps = [s.timestamp_sec for s in self._samples]

    def sync(self, frame_timestamp_sec: float) -> SyncedTelemetry:
        """Synchronize a frame timestamp to nearest/interpolated telemetry without inventing missing data."""
        if frame_timestamp_sec < 0.0:
            raise ValueError("frame_timestamp_sec must be >= 0.0")

        if not self._samples:
            return SyncedTelemetry(
                frame_timestamp_sec=frame_timestamp_sec,
                telemetry_quality="missing",
                nearest_sample_id=None,
                sample_timestamp_sec=None,
                sync_delta_sec=None,
                sample=None,
            )

        idx = bisect.bisect_left(self._timestamps, frame_timestamp_sec)
        left: Optional[TelemetrySample] = self._samples[idx - 1] if idx > 0 else None
        right: Optional[TelemetrySample] = self._samples[idx] if idx < len(self._samples) else None

        candidates: list[tuple[float, TelemetrySample]] = []
        if left is not None:
            candidates.append((abs(frame_timestamp_sec - left.timestamp_sec), left))
        if right is not None:
            candidates.append((abs(right.timestamp_sec - frame_timestamp_sec), right))
        nearest_delta, nearest = min(candidates, key=lambda item: item[0])

        # 1. Exact or near-exact match
        if nearest_delta <= self.exact_match_tolerance_sec:
            return SyncedTelemetry(
                frame_timestamp_sec=frame_timestamp_sec,
                telemetry_quality="matched",
                nearest_sample_id=nearest.sample_id,
                sample_timestamp_sec=nearest.timestamp_sec,
                sync_delta_sec=round(nearest_delta, 6),
                sample=nearest,
            )

        # 2. Bounded linear interpolation between surrounding samples
        if (
            left is not None
            and right is not None
            and right.timestamp_sec > left.timestamp_sec
            and (frame_timestamp_sec - left.timestamp_sec) <= self.max_sync_delta_sec
            and (right.timestamp_sec - frame_timestamp_sec) <= self.max_sync_delta_sec
        ):
            span = right.timestamp_sec - left.timestamp_sec
            alpha = (frame_timestamp_sec - left.timestamp_sec) / span

            interpolated = TelemetrySample(
                sample_id=nearest.sample_id,
                run_id=left.run_id,
                timestamp_sec=round(frame_timestamp_sec, 6),
                lat=_lerp(left.lat, right.lat, alpha),
                lon=_lerp(left.lon, right.lon, alpha),
                local_x_m=_lerp(left.local_x_m, right.local_x_m, alpha),
                local_y_m=_lerp(left.local_y_m, right.local_y_m, alpha),
                alt_m=_lerp(left.alt_m, right.alt_m, alpha),
                heading_deg=_lerp_heading(left.heading_deg, right.heading_deg, alpha),
                speed_mps=_lerp(left.speed_mps, right.speed_mps, alpha),
                battery_pct=_lerp(left.battery_pct, right.battery_pct, alpha),
                camera_zone_hint=nearest.camera_zone_hint,
                data_origin=nearest.data_origin,
            )
            return SyncedTelemetry(
                frame_timestamp_sec=frame_timestamp_sec,
                telemetry_quality="interpolated",
                nearest_sample_id=nearest.sample_id,
                sample_timestamp_sec=round(frame_timestamp_sec, 6),
                sync_delta_sec=round(nearest_delta, 6),
                sample=interpolated,
            )

        # 3. Stale nearest sample (exceeds max_sync_delta_sec but within stale_tolerance_sec)
        if self.stale_tolerance_sec is not None and nearest_delta <= self.stale_tolerance_sec:
            return SyncedTelemetry(
                frame_timestamp_sec=frame_timestamp_sec,
                telemetry_quality="stale",
                nearest_sample_id=nearest.sample_id,
                sample_timestamp_sec=nearest.timestamp_sec,
                sync_delta_sec=round(nearest_delta, 6),
                sample=nearest,
            )

        # 4. Missing / out-of-window telemetry: never fabricate coordinates
        return SyncedTelemetry(
            frame_timestamp_sec=frame_timestamp_sec,
            telemetry_quality="missing",
            nearest_sample_id=None,
            sample_timestamp_sec=nearest.timestamp_sec,
            sync_delta_sec=round(nearest_delta, 6) if math.isfinite(nearest_delta) else None,
            sample=None,
        )
