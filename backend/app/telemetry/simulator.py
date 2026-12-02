"""Realistic simulated drone telemetry generator for SKYTRACE."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Literal, Union

from backend.app.schemas import TelemetrySample

PatrolPattern = Literal["perimeter_loop", "hover_entrance"]

# Approximate metric conversion factors at mid-latitudes
_METERS_PER_DEG_LAT = 111_320.0


def _meters_to_lat_lon(
    origin_lat: float,
    origin_lon: float,
    dx_m: float,
    dy_m: float,
) -> tuple[float, float]:
    lat = origin_lat + (dy_m / _METERS_PER_DEG_LAT)
    cos_lat = max(math.cos(math.radians(origin_lat)), 1e-6)
    lon = origin_lon + (dx_m / (_METERS_PER_DEG_LAT * cos_lat))
    return round(lat, 7), round(lon, 7)


def _zone_hint_for_position(x_m: float, y_m: float) -> str:
    if y_m >= 20.0:
        return "zone_perimeter_north"
    if x_m <= -20.0:
        return "zone_restricted_yard"
    if x_m >= 20.0:
        return "zone_loading_bay"
    return "zone_entrance"


def generate_simulated_telemetry(
    run_id: str,
    duration_sec: float,
    sampling_hz: float = 1.0,
    *,
    origin_lat: float = 37.4219,
    origin_lon: float = -122.0840,
    cruise_alt_m: float = 25.0,
    radius_x_m: float = 40.0,
    radius_y_m: float = 30.0,
    patrol_pattern: PatrolPattern = "perimeter_loop",
    initial_battery_pct: float = 95.0,
    battery_drain_pct_per_min: float = 1.2,
) -> list[TelemetrySample]:
    """Generate deterministic timestamped simulated drone telemetry samples."""
    if duration_sec < 0.0:
        raise ValueError("duration_sec must be >= 0.0")
    if sampling_hz <= 0.0:
        raise ValueError("sampling_hz must be > 0.0")

    step_sec = 1.0 / sampling_hz
    total_steps = int(math.floor(duration_sec * sampling_hz + 1e-9)) + 1
    samples: list[TelemetrySample] = []

    angular_freq = (2.0 * math.pi) / max(duration_sec, 60.0)
    prev_x: float | None = None
    prev_y: float | None = None

    for idx in range(total_steps):
        t = round(idx * step_sec, 6)
        if t > duration_sec + 1e-9:
            break

        if patrol_pattern == "hover_entrance":
            local_x = round(1.5 * math.sin(0.25 * t), 3)
            local_y = round(-15.0 + 1.0 * math.cos(0.25 * t), 3)
            alt_m = round(cruise_alt_m + 0.3 * math.sin(0.2 * t), 3)
        else:
            theta = angular_freq * t
            local_x = round(radius_x_m * math.cos(theta), 3)
            local_y = round(radius_y_m * math.sin(theta), 3)
            alt_m = round(cruise_alt_m + 1.5 * math.sin(2.0 * theta), 3)

        if prev_x is None or prev_y is None:
            if patrol_pattern == "hover_entrance":
                heading_deg = 0.0
                speed_mps = 0.4
            else:
                heading_deg = 0.0
                speed_mps = round(radius_y_m * angular_freq, 3)
        else:
            dx = local_x - prev_x
            dy = local_y - prev_y
            dist = math.hypot(dx, dy)
            speed_mps = round(dist / step_sec, 3)
            # Aviation heading: 0 deg = North (+Y), 90 deg = East (+X)
            heading_deg = round((math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0, 2)

        prev_x, prev_y = local_x, local_y
        lat, lon = _meters_to_lat_lon(origin_lat, origin_lon, local_x, local_y)
        battery = round(max(0.0, initial_battery_pct - (t / 60.0) * battery_drain_pct_per_min), 2)
        zone_hint = (
            "zone_entrance"
            if patrol_pattern == "hover_entrance"
            else _zone_hint_for_position(local_x, local_y)
        )

        samples.append(
            TelemetrySample(
                run_id=run_id,
                timestamp_sec=t,
                lat=lat,
                lon=lon,
                local_x_m=local_x,
                local_y_m=local_y,
                alt_m=alt_m,
                heading_deg=heading_deg,
                speed_mps=speed_mps,
                battery_pct=battery,
                camera_zone_hint=zone_hint,
                data_origin="simulated_telemetry",
            )
        )

    return samples


def export_telemetry_json(samples: list[TelemetrySample], output_path: Union[Path, str]) -> Path:
    """Write simulated telemetry samples to a JSON file with explicit provenance metadata."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "data_origin": "simulated_telemetry",
        "sample_count": len(samples),
        "samples": [s.model_dump(mode="json", exclude={"sample_id"}) for s in samples],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def export_telemetry_csv(samples: list[TelemetrySample], output_path: Union[Path, str]) -> Path:
    """Write simulated telemetry samples to a CSV file preserving data_origin."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp_sec",
        "lat",
        "lon",
        "local_x_m",
        "local_y_m",
        "alt_m",
        "heading_deg",
        "speed_mps",
        "battery_pct",
        "camera_zone_hint",
        "data_origin",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            row = sample.model_dump(mode="json", include=set(fieldnames))
            writer.writerow(row)
    return path
