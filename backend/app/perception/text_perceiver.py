"""Deterministic parser converting simulated drone text descriptions into UnifiedObservation records."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union

import yaml
from pydantic import BaseModel, Field, model_validator

from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.video_ingest import make_frame_id
from backend.app.schemas import (
    Frame,
    PatrolRun,
    TelemetryOrigin,
    TelemetrySample,
    UnifiedObservation,
    VideoOrigin,
)
from backend.app.telemetry.sync import TelemetrySynchronizer

_FRAME_PREFIX_RE = re.compile(r"^\s*frame\s*\d+\s*:\s*", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"[.;]+|\b(?:and|while|then)\b", re.IGNORECASE)

_TRUCK_MAKE_MODEL_RE = re.compile(
    r"\b(?:ford\s+f-?150|ford\s+transit|chevrolet\s+silverado|toyota\s+tacoma|ram\s+1500|mercedes\s+sprinter|sprinter\s+van)\b",
    re.IGNORECASE,
)
_CAR_MAKE_MODEL_RE = re.compile(
    r"\b(?:ford\s+explorer|ford\s+escape|toyota\s+camry|toyota\s+corolla|toyota\s+rav4|"
    r"honda\s+civic|honda\s+accord|honda\s+cr-?v|chevy\s+tahoe|nissan\s+altima)\b",
    re.IGNORECASE,
)

# Ordered specifically so multi-word or specific vehicle terms match before generic 'vehicle'/'object'
_OBJECT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unknown", re.compile(r"\b(?:unknown\s+object|unidentified\s+(?:object|entity|shape|silhouette|target)|unidentified|silhouette|debris|shadow|something)\b", re.IGNORECASE)),
    ("truck", re.compile(r"\b(?:delivery\s+van|box\s+truck|pickup\s+truck|pickup|trucks?|vans?|lorry|semi)\b", re.IGNORECASE)),
    ("motorcycle", re.compile(r"\b(?:motorcycles?|motorbikes?|scooters?|mopeds?)\b", re.IGNORECASE)),
    ("bicycle", re.compile(r"\b(?:bicycles?|bikes?|cyclists?)\b", re.IGNORECASE)),
    ("bus", re.compile(r"\b(?:buses|bus|coaches?|shuttles?)\b", re.IGNORECASE)),
    ("drone", re.compile(r"\b(?:drones?|uavs?|quadcopters?)\b", re.IGNORECASE)),
    ("car", re.compile(r"\b(?:sedans?|suvs?|cars?|automobiles?|coupes?|hatchbacks?|jeeps?|vehicles?)\b", re.IGNORECASE)),
    ("person", re.compile(r"\b(?:people|persons?|pedestrians?|individuals?|men|man|women|woman|guards?|workers?|intruders?|suspects?|visitors?|someone)\b", re.IGNORECASE)),
    ("backpack", re.compile(r"\b(?:backpacks?|suitcases?|duffel\s+bags?|bags?|packages?)\b", re.IGNORECASE)),
)

_COLOR_WORDS = (
    "red",
    "blue",
    "white",
    "black",
    "silver",
    "gray",
    "grey",
    "green",
    "yellow",
    "orange",
    "brown",
    "dark",
    "light",
    "tan",
)
_COLOR_RE = re.compile(r"\b(" + "|".join(_COLOR_WORDS) + r")\b", re.IGNORECASE)

_GARMENT_RE = re.compile(
    r"\bwearing\s+(?:a|an)?\s*((?:[a-z-]+\s+){0,2}(?:jacket|coat|hoodie|vest|shirt|sweater|uniform|hat|helmet|cap))\b",
    re.IGNORECASE,
)

_VEHICLE_TYPE_RE = re.compile(
    r"\b(delivery\s+van|box\s+truck|pickup\s+truck|pickup|sedan|suv|van|coupe|hatchback|jeep|scooter|moped)\b",
    re.IGNORECASE,
)

_MAKE_MODEL_RE = re.compile(
    r"\b("
    r"ford\s+f-?150|ford\s+explorer|ford\s+transit|ford\s+escape|"
    r"toyota\s+camry|toyota\s+corolla|toyota\s+tacoma|toyota\s+rav4|"
    r"honda\s+civic|honda\s+accord|honda\s+cr-?v|"
    r"chevrolet\s+silverado|chevy\s+tahoe|mercedes\s+sprinter|sprinter\s+van|"
    r"nissan\s+altima|ram\s+1500"
    r")\b",
    re.IGNORECASE,
)

_ACTIVITY_RE = re.compile(
    r"\b(parked|idling|stopped|stationary|remains|remaining|approaching|approaches|"
    r"entering|enters|leaving|leaves|exiting|exits|walking|walks|running|runs|"
    r"loitering|loiters|circling|circles|hovering|hovers|flying|flies|passing|passes)\b",
    re.IGNORECASE,
)

_ZONE_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("zone_entrance", "Main Entrance", re.compile(r"\b(?:main\s+entrance|main\s+gate|main_gate|front\s+gate|entrance|gatehouse|entry\s+gate)\b", re.IGNORECASE)),
    ("zone_restricted_yard", "Restricted Area", re.compile(r"\b(?:restricted\s+(?:area|zone|yard)|server\s+yard|secure\s+yard)\b", re.IGNORECASE)),
    ("zone_loading_bay", "Loading Bay", re.compile(r"\b(?:loading\s+bay|loading\s+dock|cargo\s+dock)\b", re.IGNORECASE)),
    ("zone_perimeter_north", "North Perimeter", re.compile(r"\b(?:north\s+perimeter|perimeter\s+fence|perimeter|fence\s+line)\b", re.IGNORECASE)),
    ("zone_garage", "Garage", re.compile(r"\b(?:parking\s+garage|garage(?:\s+bay)?)\b", re.IGNORECASE)),
)

_LIGHTING_RE = re.compile(
    r"\b(nighttime|night|darkness|in\s+the\s+dark|after\s+dark|dusk|dawn|floodlight|daytime|daylight|morning|afternoon)\b",
    re.IGNORECASE,
)
_REFERENTIAL_RE = re.compile(r"\b(same|earlier|previously|again|returned)\b", re.IGNORECASE)
_BOUNDARY_PREPOSITION_RE = re.compile(
    r".*\b(?:approaches|approaching|toward|towards|near|beside|behind|past|into|at|by|around|next\s+to)\s+(?:the|a|an)?\s*$",
    re.IGNORECASE,
)
_NUMBER_WORD_RE = re.compile(r"\b(two|three|four|five|several|multiple)\b", re.IGNORECASE)


@dataclass(frozen=True)
class _ObjectSpan:
    start: int
    end: int
    label: str
    phrase: str


class TextScenarioFrame(BaseModel):
    """Single simulated frame description inside a structured scenario file."""

    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    description: str = ""
    zone_id: Optional[str] = None
    wall_ts_utc: Optional[datetime] = None


class TextScenarioTelemetrySample(BaseModel):
    """Optional timestamped telemetry sample embedded inside a YAML/JSON scenario."""

    timestamp_sec: float = Field(ge=0.0)
    lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    local_x_m: Optional[float] = None
    local_y_m: Optional[float] = None
    alt_m: Optional[float] = Field(default=None, ge=-50.0, le=5000.0)
    heading_deg: Optional[float] = Field(default=None, ge=0.0, le=360.0)
    speed_mps: Optional[float] = Field(default=None, ge=0.0)
    battery_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    camera_zone_hint: Optional[str] = None
    data_origin: TelemetryOrigin = "simulated_telemetry"


class TextScenario(BaseModel):
    """Reproducible text-based simulated drone patrol scenario."""

    scenario_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    category: str = Field(min_length=1)
    description: str = ""
    fps_simulated: float = Field(default=1.0, gt=0.0)
    frames: list[TextScenarioFrame] = Field(default_factory=list)
    telemetry_samples: list[TextScenarioTelemetrySample] = Field(default_factory=list)
    telemetry_exact_match_tolerance_sec: Optional[float] = Field(default=None, ge=0.0)
    telemetry_max_sync_delta_sec: Optional[float] = Field(default=None, ge=0.0)
    telemetry_stale_tolerance_sec: Optional[float] = Field(default=None, ge=0.0)

    @model_validator(mode="before")
    @classmethod
    def _accept_telemetry_alias(cls, data: object) -> object:
        if isinstance(data, dict) and "telemetry" in data and "telemetry_samples" not in data:
            copied = dict(data)
            copied["telemetry_samples"] = copied.pop("telemetry")
            return copied
        return data


class TextScenarioIngestResult(BaseModel):
    """Result of ingesting a simulated text scenario into EventMemoryRepository."""

    run: PatrolRun
    frames: list[Frame]
    observations: list[UnifiedObservation]


def _normalize_color(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    c = raw.strip().lower()
    return "gray" if c == "grey" else c


def _extract_zone(text: str, zone_hint: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    for z_id, z_label, pattern in _ZONE_PATTERNS:
        if pattern.search(text):
            return z_id, z_label
    if zone_hint:
        return zone_hint, zone_hint
    return None, None


def _find_object_spans(clause: str) -> list[_ObjectSpan]:
    candidates: list[_ObjectSpan] = []
    for label, pattern in _OBJECT_PATTERNS:
        for match in pattern.finditer(clause):
            candidates.append(
                _ObjectSpan(
                    start=match.start(),
                    end=match.end(),
                    label=label,
                    phrase=match.group(0),
                )
            )
    if not candidates:
        for label, pattern in (("truck", _TRUCK_MAKE_MODEL_RE), ("car", _CAR_MAKE_MODEL_RE)):
            for match in pattern.finditer(clause):
                candidates.append(
                    _ObjectSpan(
                        start=match.start(),
                        end=match.end(),
                        label=label,
                        phrase=match.group(0),
                    )
                )
    # Prefer earlier start, then longer match; drop overlaps
    candidates.sort(key=lambda s: (s.start, -(s.end - s.start)))
    accepted: list[_ObjectSpan] = []
    last_end = -1
    for span in candidates:
        if span.start >= last_end:
            accepted.append(span)
            last_end = span.end
    return accepted


def parse_frame_description(
    description: str,
    *,
    frame_id: str,
    run_id: str,
    timestamp_sec: float,
    zone_hint: Optional[str] = None,
) -> list[UnifiedObservation]:
    """Parse a simulated text frame description into UnifiedObservation models."""
    original_desc = description.strip()
    if not original_desc:
        return [
            UnifiedObservation(
                observation_id=f"obs_{frame_id}_t0000",
                run_id=run_id,
                frame_id=frame_id,
                timestamp_sec=timestamp_sec,
                source_type="text",
                object_label="unknown",
                attributes={"missing_description": True},
                description="",
                zone_id=zone_hint,
                uncertainty_notes=[
                    "Missing or empty frame description; no objects could be extracted.",
                ],
            )
        ]

    cleaned = _FRAME_PREFIX_RE.sub("", original_desc)
    lighting_match = _LIGHTING_RE.search(cleaned)
    frame_lighting = lighting_match.group(1).lower() if lighting_match else None
    referential_match = _REFERENTIAL_RE.search(cleaned)
    frame_zone_id, frame_zone_label = _extract_zone(cleaned, zone_hint)

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(cleaned) if c and c.strip()]
    observations: list[UnifiedObservation] = []
    obs_idx = 0

    for clause in clauses:
        spans = _find_object_spans(clause)
        if not spans:
            continue

        clause_zone_id, clause_zone_label = _extract_zone(clause, None)
        zone_id = clause_zone_id or frame_zone_id
        zone_label = clause_zone_label or frame_zone_label

        for idx, span in enumerate(spans):
            left_bound = spans[idx - 1].end if idx > 0 else 0
            right_bound = spans[idx + 1].start if idx + 1 < len(spans) else len(clause)

            left_ctx = clause[left_bound:span.start]
            if idx > 0 and _BOUNDARY_PREPOSITION_RE.match(left_ctx):
                # Do not steal modifiers from the preceding object across a relational verb/prep
                left_ctx = ""
            right_ctx = clause[span.end:right_bound]

            # Stop right-context modifiers before relational prepositions leading to the next object
            if idx + 1 < len(spans):
                rel_split = re.split(
                    r"\b(?:approaches|approaching|toward|towards|near|beside|behind|past)\b",
                    right_ctx,
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )
                right_mod_ctx = rel_split[0]
            else:
                right_mod_ctx = right_ctx

            local_ctx = f"{left_ctx} {span.phrase} {right_mod_ctx}".strip()
            attrs: dict[str, Any] = {"matched_phrase": span.phrase.lower()}
            uncertainty: list[str] = []

            garment_match = _GARMENT_RE.search(right_mod_ctx)
            color: Optional[str] = None
            if garment_match:
                clothing_phrase = " ".join(garment_match.group(1).lower().split())
                attrs["clothing"] = clothing_phrase
                g_color = _COLOR_RE.search(clothing_phrase)
                if g_color:
                    color = _normalize_color(g_color.group(1))
            if color is None:
                c_match = _COLOR_RE.search(left_ctx) or _COLOR_RE.search(span.phrase)
                if c_match:
                    color = _normalize_color(c_match.group(1))

            make_model_match = _MAKE_MODEL_RE.search(local_ctx)
            make_model = (
                " ".join(make_model_match.group(1).split()).title()
                if make_model_match
                else None
            )

            vtype_match = _VEHICLE_TYPE_RE.search(local_ctx)
            if vtype_match and span.label in {"car", "truck", "motorcycle", "bus"}:
                attrs["vehicle_type"] = " ".join(vtype_match.group(1).lower().split())

            act_match = _ACTIVITY_RE.search(right_ctx) or _ACTIVITY_RE.search(left_ctx)
            if act_match:
                attrs["activity"] = act_match.group(1).lower()

            qty_match = _NUMBER_WORD_RE.search(left_ctx)
            if qty_match:
                attrs["quantity_hint"] = qty_match.group(1).lower()

            if zone_label:
                attrs["zone_label"] = zone_label
            if frame_lighting:
                attrs["lighting"] = frame_lighting
                if frame_lighting in {"night", "nighttime", "dark", "darkness", "dusk"}:
                    uncertainty.append(
                        f"Low-light conditions ('{frame_lighting}') reduce attribute certainty."
                    )

            if referential_match and _REFERENTIAL_RE.search(left_ctx + " " + clause):
                attrs["referential_phrase"] = referential_match.group(1).lower()
                uncertainty.append(
                    f"Description uses referential phrasing ('{referential_match.group(1).lower()}'); "
                    "physical identity across frames is unverified."
                )

            if span.label == "unknown":
                uncertainty.append(
                    "Unrecognized or ambiguous object in text description; manual verification advised."
                )
            elif color is None and make_model is None:
                uncertainty.append(
                    "Distinguishing attributes (color/make/model) not stated in frame description."
                )

            observations.append(
                UnifiedObservation(
                    observation_id=f"obs_{frame_id}_t{obs_idx:04d}",
                    run_id=run_id,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    source_type="text",
                    object_label=span.label,
                    attributes=attrs,
                    color=color,
                    vehicle_make_model=make_model,
                    bbox=None,
                    confidence=None,
                    confidence_tier=None,
                    tracker_id=None,
                    detection_id=None,
                    description=original_desc,
                    zone_id=zone_id,
                    uncertainty_notes=list(dict.fromkeys(uncertainty)),
                    descriptor=None,
                )
            )
            obs_idx += 1

    if not observations:
        observations.append(
            UnifiedObservation(
                observation_id=f"obs_{frame_id}_t0000",
                run_id=run_id,
                frame_id=frame_id,
                timestamp_sec=timestamp_sec,
                source_type="text",
                object_label="unknown",
                attributes={"unparsed_text": True},
                description=original_desc,
                zone_id=frame_zone_id,
                uncertainty_notes=[
                    "No known security object keyword matched description; recorded as unknown.",
                ],
            )
        )

    return observations


def load_text_scenario(scenario_path: Union[Path, str]) -> TextScenario:
    """Load and validate a simulated text patrol scenario JSON or YAML file."""
    path = Path(scenario_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Scenario file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        raw = yaml.safe_load(text) or {}
        if isinstance(raw, dict) and "scenario" in raw and isinstance(raw["scenario"], dict):
            raw = raw["scenario"]
        return TextScenario.model_validate(raw)
    return TextScenario.model_validate_json(text)


def ingest_text_scenario(
    repo: EventMemoryRepository,
    scenario: TextScenario,
    *,
    run_id: Optional[str] = None,
    source_label: Optional[str] = None,
    video_origin: VideoOrigin = "synthetic_scenario",
    telemetry_samples: Optional[list[TelemetrySample]] = None,
    exact_match_tolerance_sec: Optional[float] = None,
    max_sync_delta_sec: Optional[float] = None,
    stale_tolerance_sec: Optional[float] = None,
) -> TextScenarioIngestResult:
    """Persist a simulated text scenario's PatrolRun, Frames, and UnifiedObservations."""
    active_run_id = run_id or f"run_{scenario.scenario_id}"
    if telemetry_samples is not None:
        samples = list(telemetry_samples)
    elif scenario.telemetry_samples:
        samples = [
            TelemetrySample(run_id=active_run_id, **s.model_dump())
            for s in scenario.telemetry_samples
        ]
    else:
        samples = []
    tel_origin = samples[0].data_origin if samples else "none"

    exact_tol = (
        exact_match_tolerance_sec
        if exact_match_tolerance_sec is not None
        else (
            scenario.telemetry_exact_match_tolerance_sec
            if scenario.telemetry_exact_match_tolerance_sec is not None
            else 0.5
        )
    )
    max_tol = (
        max_sync_delta_sec
        if max_sync_delta_sec is not None
        else (
            scenario.telemetry_max_sync_delta_sec
            if scenario.telemetry_max_sync_delta_sec is not None
            else 2.0
        )
    )
    stale_tol = (
        stale_tolerance_sec
        if stale_tolerance_sec is not None
        else scenario.telemetry_stale_tolerance_sec
    )

    repo.create_patrol_run(
        PatrolRun(
            run_id=active_run_id,
            video_path=source_label or f"simulated_scenario://{scenario.scenario_id}",
            video_origin=video_origin,
            telemetry_origin=tel_origin,
            fps_source=scenario.fps_simulated,
            fps_analyzed=scenario.fps_simulated,
            status="running",
        )
    )

    saved_samples = repo.add_telemetry_samples(
        [s.model_copy(update={"run_id": active_run_id}) for s in samples]
    )
    syncer = TelemetrySynchronizer(
        saved_samples,
        exact_match_tolerance_sec=exact_tol,
        max_sync_delta_sec=max_tol,
        stale_tolerance_sec=stale_tol,
    )

    persisted_frames: list[Frame] = []
    all_observations: list[UnifiedObservation] = []

    for sf in sorted(scenario.frames, key=lambda f: f.frame_index):
        frame_id = make_frame_id(active_run_id, sf.frame_index)
        synced = syncer.sync(sf.timestamp_sec)
        frame = repo.create_frame(
            Frame(
                frame_id=frame_id,
                run_id=active_run_id,
                frame_index=sf.frame_index,
                timestamp_sec=sf.timestamp_sec,
                wall_ts_utc=sf.wall_ts_utc,
                telemetry_sample_id=synced.nearest_sample_id,
                telemetry_quality=synced.telemetry_quality,
                keyframe_path=None,
                width=None,
                height=None,
            )
        )
        persisted_frames.append(frame)
        parsed = parse_frame_description(
            sf.description,
            frame_id=frame.frame_id,
            run_id=active_run_id,
            timestamp_sec=sf.timestamp_sec,
            zone_hint=sf.zone_id,
        )
        all_observations.extend(parsed)

    repo.add_observations(all_observations)
    updated_run = repo.update_patrol_run(
        active_run_id,
        status="completed",
        pipeline_metrics={
            "source_mode": "text_simulated",
            "scenario_id": scenario.scenario_id,
            "frames_indexed": len(persisted_frames),
            "observations_count": len(all_observations),
        },
    )
    return TextScenarioIngestResult(
        run=updated_run,
        frames=persisted_frames,
        observations=all_observations,
    )
