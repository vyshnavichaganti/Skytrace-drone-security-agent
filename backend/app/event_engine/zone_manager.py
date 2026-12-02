"""Configurable monitored zone definitions and observation spatial resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field, model_validator

from backend.app.config import PROJECT_ROOT
from backend.app.schemas import (
    RestrictionLevel,
    TelemetryQuality,
    TelemetrySample,
    UnifiedObservation,
)


class ZoneConfigError(Exception):
    """Raised when zones YAML configuration cannot be loaded or validated."""


class ZonePolicy(BaseModel):
    """Per-zone rule policy flags."""

    repeat_entry: bool = False


class ZoneDefinition(BaseModel):
    """Configurable security zone with optional normalized polygon and text aliases."""

    zone_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    restriction_level: RestrictionLevel = "monitored"
    policy: ZonePolicy = Field(default_factory=ZonePolicy)
    coordinate_frame: Literal["image_normalized", "telemetry_site_xy"] = "image_normalized"
    polygon: list[tuple[float, float]] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_repeat_entry_policy(cls, data: object) -> object:
        if isinstance(data, dict) and "repeat_entry" in data and "policy" not in data:
            copied = dict(data)
            copied["policy"] = {"repeat_entry": bool(copied.pop("repeat_entry"))}
            return copied
        return data


class ZoneResolution(BaseModel):
    """Result of resolving a UnifiedObservation to a monitored zone without inventing data."""

    zone_id: str
    zone_label: str
    restriction_level: RestrictionLevel
    policy: ZonePolicy = Field(default_factory=ZonePolicy)
    coordinate_frame: Literal["image_normalized", "telemetry_site_xy"] = "image_normalized"
    resolution_source: Literal[
        "explicit_observation",
        "bbox_polygon",
        "telemetry_hint",
        "unassigned",
    ]
    location_certainty: Literal["explicit", "geometric", "telemetry_hint_uncertain", "missing"]
    uncertainty_notes: list[str] = Field(default_factory=list)


def point_in_polygon(x: float, y: float, polygon: list[tuple[float, float]]) -> bool:
    """Deterministic ray-casting point-in-polygon check."""
    if len(polygon) < 3:
        return False

    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        # Treat exact vertex/horizontal boundary hits safely
        intersects = ((y1 > y) != (y2 > y)) and (
            x < (x2 - x1) * (y - y1) / ((y2 - y1) if abs(y2 - y1) > 1e-12 else 1e-12) + x1
        )
        if intersects:
            inside = not inside
    return inside


class ZoneManager:
    """Manages configurable monitored zones for both text and visual observations."""

    def __init__(self, zones: list[ZoneDefinition]) -> None:
        self._zones = list(zones)
        self._by_id: dict[str, ZoneDefinition] = {z.zone_id: z for z in self._zones}
        self._alias_map: dict[str, ZoneDefinition] = {}
        for z in self._zones:
            self._alias_map[z.zone_id.lower()] = z
            self._alias_map[z.label.lower()] = z
            for alias in z.aliases:
                self._alias_map[alias.strip().lower()] = z

    @classmethod
    def from_yaml(
        cls,
        config_path: Optional[Union[Path, str]] = None,
    ) -> ZoneManager:
        path = Path(config_path) if config_path is not None else (PROJECT_ROOT / "backend" / "config" / "zones.yaml")
        if not path.exists() or not path.is_file():
            raise ZoneConfigError(f"Zones config file not found: {path}")
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ZoneConfigError(f"Invalid YAML in {path}: {exc}") from exc

        zone_items = raw.get("zones")
        if not isinstance(zone_items, list):
            raise ZoneConfigError(f"Zones config {path} must define a 'zones' list")

        try:
            zones = [ZoneDefinition.model_validate(item) for item in zone_items]
        except Exception as exc:
            raise ZoneConfigError(f"Invalid zone definition in {path}: {exc}") from exc
        return cls(zones)

    def get_zone(self, zone_id: str) -> Optional[ZoneDefinition]:
        return self._by_id.get(zone_id) or self._alias_map.get(zone_id.strip().lower())

    def list_zones(self) -> list[ZoneDefinition]:
        return list(self._zones)

    def resolve_zone(
        self,
        obs: UnifiedObservation,
        *,
        telemetry: Optional[TelemetrySample] = None,
        telemetry_quality: TelemetryQuality = "missing",
    ) -> ZoneResolution:
        """Resolve zone metadata conservatively without inventing missing location data."""
        # 1. Explicit zone reference already on observation
        if obs.zone_id:
            zone_def = self.get_zone(obs.zone_id)
            if zone_def is not None:
                return ZoneResolution(
                    zone_id=zone_def.zone_id,
                    zone_label=zone_def.label,
                    restriction_level=zone_def.restriction_level,
                    policy=zone_def.policy,
                    coordinate_frame=zone_def.coordinate_frame,
                    resolution_source="explicit_observation",
                    location_certainty="explicit",
                )
            return ZoneResolution(
                zone_id=obs.zone_id,
                zone_label=str(obs.attributes.get("zone_label") or obs.zone_id),
                restriction_level="monitored",
                coordinate_frame="image_normalized",
                resolution_source="explicit_observation",
                location_certainty="explicit",
                uncertainty_notes=[
                    f"Zone '{obs.zone_id}' not found in configured zones; defaulted to 'monitored'."
                ],
            )

        # 2. Text-based observation without explicit zone: check alias label, else unassigned
        if obs.source_type == "text":
            label_hint = obs.attributes.get("zone_label")
            if isinstance(label_hint, str) and label_hint.strip():
                zone_def = self.get_zone(label_hint)
                if zone_def is not None:
                    return ZoneResolution(
                        zone_id=zone_def.zone_id,
                        zone_label=zone_def.label,
                        restriction_level=zone_def.restriction_level,
                        policy=zone_def.policy,
                        coordinate_frame=zone_def.coordinate_frame,
                        resolution_source="explicit_observation",
                        location_certainty="explicit",
                    )
            return ZoneResolution(
                zone_id="zone_unassigned",
                zone_label="Unassigned Location",
                restriction_level="public",
                coordinate_frame="image_normalized",
                resolution_source="unassigned",
                location_certainty="missing",
                uncertainty_notes=[
                    "Zone location not specified in text observation; spatial rules will not assume restricted entry."
                ],
            )

        # 3. Visual observation: evaluate bottom-center ground anchor against configured polygons
        if obs.bbox is not None:
            anchor_x = (obs.bbox.x1 + obs.bbox.x2) / 2.0
            anchor_y = obs.bbox.y2
            # Evaluate restricted zones first when polygons touch/overlap
            ordered = sorted(
                self._zones,
                key=lambda z: 0 if z.restriction_level == "restricted" else 1,
            )
            for zone_def in ordered:
                if zone_def.polygon and point_in_polygon(anchor_x, anchor_y, zone_def.polygon):
                    return ZoneResolution(
                        zone_id=zone_def.zone_id,
                        zone_label=zone_def.label,
                        restriction_level=zone_def.restriction_level,
                        policy=zone_def.policy,
                        coordinate_frame=zone_def.coordinate_frame,
                        resolution_source="bbox_polygon",
                        location_certainty="geometric",
                    )

        # 4. Fallback to reliable telemetry camera_zone_hint only if telemetry is fresh
        if telemetry is not None and telemetry_quality not in {"missing", "stale"} and telemetry.camera_zone_hint:
            zone_def = self.get_zone(telemetry.camera_zone_hint)
            if zone_def is not None:
                return ZoneResolution(
                    zone_id=zone_def.zone_id,
                    zone_label=zone_def.label,
                    restriction_level=zone_def.restriction_level,
                    policy=zone_def.policy,
                    coordinate_frame="telemetry_site_xy",
                    resolution_source="telemetry_hint",
                    location_certainty="telemetry_hint_uncertain",
                    uncertainty_notes=[
                        "Zone inferred from drone telemetry camera_zone_hint; exact target ground coordinates unverified."
                    ],
                )

        # 5. Missing location information -> unassigned (never invent location)
        return ZoneResolution(
            zone_id="zone_unassigned",
            zone_label="Unassigned Location",
            restriction_level="public",
            coordinate_frame="image_normalized",
            resolution_source="unassigned",
            location_certainty="missing",
            uncertainty_notes=[
                "Location could not be verified from visual zone polygons or telemetry."
            ],
        )
