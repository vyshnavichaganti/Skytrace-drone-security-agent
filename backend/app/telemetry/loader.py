"""CSV and JSON loader for drone telemetry logs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Optional, Union

from pydantic import ValidationError

from backend.app.schemas import TelemetryOrigin, TelemetrySample


class TelemetryLoadError(Exception):
    """Raised when a telemetry CSV or JSON file cannot be parsed or validated."""


def _parse_optional_float(raw: Any) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        return float(stripped)
    return float(raw)


def _parse_optional_str(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    text = str(raw).strip()
    return text if text else None


def _row_to_sample(
    row: dict[str, Any],
    run_id: str,
    default_origin: TelemetryOrigin,
    row_index: int,
) -> TelemetrySample:
    if "timestamp_sec" not in row or row["timestamp_sec"] in (None, ""):
        raise TelemetryLoadError(f"Row {row_index}: missing required 'timestamp_sec' field")

    origin_raw = _parse_optional_str(row.get("data_origin")) or default_origin
    try:
        return TelemetrySample(
            run_id=run_id,
            timestamp_sec=float(row["timestamp_sec"]),
            lat=_parse_optional_float(row.get("lat")),
            lon=_parse_optional_float(row.get("lon")),
            local_x_m=_parse_optional_float(row.get("local_x_m")),
            local_y_m=_parse_optional_float(row.get("local_y_m")),
            alt_m=_parse_optional_float(row.get("alt_m")),
            heading_deg=_parse_optional_float(row.get("heading_deg")),
            speed_mps=_parse_optional_float(row.get("speed_mps")),
            battery_pct=_parse_optional_float(row.get("battery_pct")),
            camera_zone_hint=_parse_optional_str(row.get("camera_zone_hint")),
            data_origin=origin_raw,  # type: ignore[arg-type]
        )
    except (ValueError, TypeError, ValidationError) as exc:
        raise TelemetryLoadError(f"Row {row_index}: invalid telemetry values: {exc}") from exc


def load_telemetry_file(
    file_path: Union[Path, str],
    run_id: str,
    default_origin: TelemetryOrigin = "simulated_telemetry",
) -> list[TelemetrySample]:
    """Load and validate telemetry samples from a CSV or JSON file sorted by timestamp_sec."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise TelemetryLoadError(f"Telemetry file not found: {path}")

    suffix = path.suffix.lower()
    samples: list[TelemetrySample] = []

    if suffix == ".csv":
        try:
            with path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None:
                    raise TelemetryLoadError(f"Empty CSV telemetry file: {path}")
                for idx, row in enumerate(reader, start=1):
                    samples.append(_row_to_sample(row, run_id, default_origin, idx))
        except csv.Error as exc:
            raise TelemetryLoadError(f"Malformed CSV in {path}: {exc}") from exc

    elif suffix == ".json":
        try:
            raw_data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TelemetryLoadError(f"Malformed JSON in {path}: {exc}") from exc

        file_origin: TelemetryOrigin = default_origin
        if isinstance(raw_data, dict):
            if isinstance(raw_data.get("data_origin"), str):
                file_origin = raw_data["data_origin"]  # type: ignore[assignment]
            rows = raw_data.get("samples")
            if not isinstance(rows, list):
                raise TelemetryLoadError(f"JSON telemetry object in {path} must contain 'samples' list")
        elif isinstance(raw_data, list):
            rows = raw_data
        else:
            raise TelemetryLoadError(f"JSON telemetry in {path} must be a list or object with 'samples'")

        for idx, row in enumerate(rows, start=1):
            if not isinstance(row, dict):
                raise TelemetryLoadError(f"Row {idx}: JSON telemetry item must be an object")
            samples.append(_row_to_sample(row, run_id, file_origin, idx))

    else:
        raise TelemetryLoadError(f"Unsupported telemetry extension '{suffix}'; expected .csv or .json")

    samples.sort(key=lambda s: s.timestamp_sec)
    return samples
