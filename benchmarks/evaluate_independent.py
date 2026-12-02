"""Task 3: Independent extraction accuracy and scenario alert evaluation (non-circular dataset)."""

from __future__ import annotations

import csv
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from backend.app.alerts.engine import AlertEngine, RulesRegistry
from backend.app.config import PROJECT_ROOT
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.event_engine.zone_manager import ZoneManager
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.text_perceiver import (
    TextScenario,
    TextScenarioFrame,
    ingest_text_scenario,
    parse_frame_description,
)
from backend.app.schemas import TelemetrySample
from benchmarks.evaluate_events import compute_prf
from benchmarks.run_benchmarks import LatencyStats, compute_latency_stats

RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"
INDEPENDENT_DATA_PATH = PROJECT_ROOT / "data" / "simulated" / "independent_eval_cases.json"


class IndependentExtractionCase(BaseModel):
    case_id: str
    split: Literal["dev", "held_out"] = "dev"
    category: str  # paraphrase | synonym | missing_attr | conflicting | typo
    text: str
    zone_hint: Optional[str] = None
    expected_object_label: str
    expected_color: Optional[str] = None
    expected_vehicle_type: Optional[str] = None
    expected_zone_id: Optional[str] = None
    expected_clothing: Optional[str] = None
    expected_activity: Optional[str] = None
    expected_make_model: Optional[str] = None


class IndependentScenarioCase(BaseModel):
    eval_id: str
    split: Literal["dev", "held_out"] = "dev"
    title: str
    category: str
    include_telemetry: bool = True
    prior_frames: list[dict[str, Any]] = Field(default_factory=list)
    frames: list[dict[str, Any]]
    expected_rule_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class ExtractionCaseOutcome(BaseModel):
    case_id: str
    split: Literal["dev", "held_out"] = "dev"
    category: str
    text: str
    object_correct: bool
    color_correct: Optional[bool] = None
    vehicle_type_correct: Optional[bool] = None
    zone_correct: bool
    explicit_attr_correct: Optional[bool] = None
    predicted_label: str
    predicted_color: Optional[str] = None
    predicted_vehicle_type: Optional[str] = None
    predicted_zone_id: Optional[str] = None
    predicted_attributes: dict[str, Any] = Field(default_factory=dict)


class IndependentScenarioOutcome(BaseModel):
    eval_id: str
    split: Literal["dev", "held_out"] = "dev"
    title: str
    category: str
    expected_rules: list[str]
    predicted_rules: list[str]
    tp: int
    fp: int
    fn: int
    alert_latency_ms: float
    is_identity_verified_flags: list[bool] = Field(default_factory=list)


class ExtractionSplitMetrics(BaseModel):
    split: str
    total_cases: int
    object_label_accuracy: float
    color_accuracy: Optional[float]
    vehicle_type_accuracy: Optional[float]
    zone_accuracy: float
    explicit_attributes_accuracy: Optional[float]


class ScenarioSplitMetrics(BaseModel):
    split: str
    total_cases: int
    tp: int
    fp: int
    fn: int
    precision: Optional[float]
    recall: Optional[float]
    f1: Optional[float]


class IndependentEvaluationReport(BaseModel):
    extraction_total_cases: int
    object_label_accuracy: float
    color_accuracy: Optional[float]
    vehicle_type_accuracy: Optional[float]
    zone_accuracy: float
    explicit_attributes_accuracy: Optional[float]
    dev_extraction: ExtractionSplitMetrics
    held_out_extraction: ExtractionSplitMetrics
    extraction_cases: list[ExtractionCaseOutcome]
    scenario_total_cases: int
    alert_precision: Optional[float]
    alert_recall: Optional[float]
    alert_f1: Optional[float]
    dev_scenarios: ScenarioSplitMetrics
    held_out_scenarios: ScenarioSplitMetrics
    alert_latency_stats: LatencyStats
    scenarios: list[IndependentScenarioOutcome]


def build_independent_dataset() -> dict[str, Any]:
    """Manually authored test cases independent of parser generation templates."""
    extraction_cases = [
        IndependentExtractionCase(
            case_id="ext_01_paraphrase_van",
            category="paraphrase",
            text="A white box truck paused outside the cargo dock during morning shift.",
            expected_object_label="truck",
            expected_color="white",
            expected_vehicle_type="box truck",
            expected_zone_id="zone_loading_bay",
        ),
        IndependentExtractionCase(
            case_id="ext_02_synonym_pedestrian",
            category="synonym",
            text="Pedestrian wearing a red jacket strolling beside the front gate.",
            expected_object_label="person",
            expected_color="red",
            expected_zone_id="zone_entrance",
            expected_clothing="red jacket",
        ),
        IndependentExtractionCase(
            case_id="ext_03_synonym_lorry",
            category="synonym",
            text="Heavy commercial lorry reversing near the loading dock.",
            expected_object_label="truck",
            expected_vehicle_type="lorry",
            expected_zone_id="zone_loading_bay",
        ),
        IndependentExtractionCase(
            case_id="ext_04_paraphrase_sedan",
            category="paraphrase",
            text="Silver Honda Civic coupe idling near the gatehouse.",
            expected_object_label="car",
            expected_color="silver",
            expected_vehicle_type="coupe",
            expected_zone_id="zone_entrance",
            expected_activity="idling",
            expected_make_model="Honda Civic",
        ),
        IndependentExtractionCase(
            case_id="ext_05_synonym_uav",
            category="synonym",
            text="Small black quadcopter hovering above the secure yard.",
            expected_object_label="drone",
            expected_color="black",
            expected_zone_id="zone_restricted_yard",
            expected_activity="hovering",
        ),
        IndependentExtractionCase(
            case_id="ext_06_synonym_hatchback",
            category="paraphrase",
            text="Blue hatchback entering past the entry gate.",
            expected_object_label="car",
            expected_color="blue",
            expected_vehicle_type="hatchback",
            expected_zone_id="zone_entrance",
            expected_activity="entering",
        ),
        IndependentExtractionCase(
            case_id="ext_07_missing_attrs_person",
            category="missing_attr",
            text="Someone walked across the perimeter fence.",
            expected_object_label="person",
            expected_zone_id="zone_perimeter_north",
        ),
        IndependentExtractionCase(
            case_id="ext_08_missing_attrs_zone",
            category="missing_attr",
            text="Vehicle observed moving briefly.",
            expected_object_label="car",
            expected_zone_id=None,
        ),
        IndependentExtractionCase(
            case_id="ext_09_synonym_crimson_coat",
            category="synonym",
            text="Individual wearing a crimson coat near the north perimeter.",
            expected_object_label="person",
            expected_color="red",
            expected_zone_id="zone_perimeter_north",
            expected_clothing="crimson coat",
        ),
        IndependentExtractionCase(
            case_id="ext_10_synonym_navy_suv",
            category="synonym",
            text="Navy Ford Explorer SUV parked inside the server yard.",
            expected_object_label="car",
            expected_color="blue",
            expected_vehicle_type="suv",
            expected_zone_id="zone_restricted_yard",
            expected_activity="parked",
            expected_make_model="Ford Explorer",
        ),
        IndependentExtractionCase(
            case_id="ext_11_typo_vehicle",
            category="typo",
            text="Silvr sedan parked near the main entrnce.",
            expected_object_label="car",
            expected_color="silver",
            expected_vehicle_type="sedan",
            expected_zone_id="zone_entrance",
            expected_activity="parked",
        ),
        IndependentExtractionCase(
            case_id="ext_12_typo_truck",
            category="typo",
            text="Blak Ford F-150 pikup approaching loading bay.",
            expected_object_label="truck",
            expected_color="black",
            expected_vehicle_type="pickup",
            expected_zone_id="zone_loading_bay",
            expected_activity="approaching",
            expected_make_model="Ford F-150",
        ),
        IndependentExtractionCase(
            case_id="ext_13_paraphrase_grey",
            category="paraphrase",
            text="Dark grey motorcycle passing along the fence line.",
            expected_object_label="motorcycle",
            expected_color="gray",
            expected_zone_id="zone_perimeter_north",
            expected_activity="passing",
        ),
        IndependentExtractionCase(
            case_id="ext_14_unknown_shape",
            category="missing_attr",
            text="Unidentified silhouette drifting near the perimeter.",
            expected_object_label="unknown",
            expected_zone_id="zone_perimeter_north",
        ),
        IndependentExtractionCase(
            case_id="ext_15_conflicting_text",
            category="conflicting",
            text="Unclear daytime reflection, possibly dark jacket person or shadow near entrance.",
            expected_object_label="person",
            expected_zone_id="zone_entrance",
            expected_clothing="dark jacket",
        ),
        IndependentExtractionCase(
            case_id="ext_16_shuttle_bus",
            category="synonym",
            text="White employee shuttle bus stopped at the main entrance.",
            expected_object_label="bus",
            expected_color="white",
            expected_zone_id="zone_entrance",
            expected_activity="stopped",
        ),
        IndependentExtractionCase(
            case_id="ext_17_cyclist",
            category="synonym",
            text="Cyclist wearing a yellow vest riding past the north perimeter.",
            expected_object_label="bicycle",
            expected_color="yellow",
            expected_zone_id="zone_perimeter_north",
            expected_clothing="yellow vest",
        ),
        IndependentExtractionCase(
            case_id="ext_18_sprinter",
            category="paraphrase",
            text="Silver Mercedes Sprinter delivery van near the loading bay.",
            expected_object_label="truck",
            expected_color="silver",
            expected_vehicle_type="delivery van",
            expected_zone_id="zone_loading_bay",
            expected_make_model="Mercedes Sprinter",
        ),
        IndependentExtractionCase(
            case_id="ext_19_dark_hoodie",
            category="paraphrase",
            text="Person wearing a black hoodie loitering by the restricted yard.",
            expected_object_label="person",
            expected_color="black",
            expected_zone_id="zone_restricted_yard",
            expected_clothing="black hoodie",
            expected_activity="loitering",
        ),
        IndependentExtractionCase(
            case_id="ext_20_empty_desc",
            split="dev",
            category="missing_attr",
            text="",
            zone_hint=None,
            expected_object_label="unknown",
            expected_zone_id=None,
        ),
        # Held-out partition (authored independently; parser NEVER tuned against this partition)
        IndependentExtractionCase(
            case_id="ext_ho_01_navy_pickup",
            split="held_out",
            category="paraphrase",
            text="Navy pickup truck waiting near loading bay 1.",
            expected_object_label="truck",
            expected_color="blue",
            expected_vehicle_type="pickup truck",
            expected_zone_id="zone_loading_bay",
            expected_activity="waiting",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_02_contractor_coat",
            split="held_out",
            category="synonym",
            text="Security contractor in a grey coat walking along north fence.",
            expected_object_label="person",
            expected_color="gray",
            expected_zone_id="zone_perimeter_north",
            expected_clothing="grey coat",
            expected_activity="walking",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_03_toyota_tacoma",
            split="held_out",
            category="paraphrase",
            text="White Toyota Tacoma pickup entering main gate.",
            expected_object_label="truck",
            expected_color="white",
            expected_vehicle_type="pickup truck",
            expected_zone_id="zone_entrance",
            expected_make_model="Toyota Tacoma",
            expected_activity="entering",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_04_burgundy_suv",
            split="held_out",
            category="synonym",
            text="Burgundy SUV parked inside parking garage.",
            expected_object_label="car",
            expected_color="red",
            expected_vehicle_type="suv",
            expected_zone_id="zone_garage",
            expected_activity="parked",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_05_visitor_backpack",
            split="held_out",
            category="paraphrase",
            text="Lone visitor near the restricted yard wearing a dark hoodie.",
            expected_object_label="person",
            expected_color="black",
            expected_zone_id="zone_restricted_yard",
            expected_clothing="dark hoodie",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_06_charcoal_cargo_van",
            split="held_out",
            category="synonym",
            text="Charcoal cargo van reversing at loading dock.",
            expected_object_label="truck",
            expected_color="gray",
            expected_vehicle_type="cargo van",
            expected_zone_id="zone_loading_bay",
            expected_activity="reversing",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_07_orange_safety_vest",
            split="held_out",
            category="paraphrase",
            text="Worker wearing orange safety vest crossing main entrance.",
            expected_object_label="person",
            expected_color="orange",
            expected_zone_id="zone_entrance",
            expected_clothing="orange safety vest",
            expected_activity="crossing",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_08_maroon_sedan",
            split="held_out",
            category="synonym",
            text="Maroon sedan leaving the garage lane.",
            expected_object_label="car",
            expected_color="red",
            expected_vehicle_type="sedan",
            expected_zone_id="zone_garage",
            expected_activity="leaving",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_09_fog_unknown",
            split="held_out",
            category="missing_attr",
            text="Unidentified shape moving near north perimeter in dense fog.",
            expected_object_label="unknown",
            expected_zone_id="zone_perimeter_north",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_10_green_utility_cart",
            split="held_out",
            category="synonym",
            text="Green utility cart stopped beside south storage bay.",
            zone_hint="zone_loading_bay",
            expected_object_label="truck",
            expected_color="green",
            expected_zone_id="zone_loading_bay",
            expected_activity="stopped",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_11_white_panel_van",
            split="held_out",
            category="paraphrase",
            text="White panel van parked outside restricted yard gate.",
            expected_object_label="truck",
            expected_color="white",
            expected_vehicle_type="panel van",
            expected_zone_id="zone_restricted_yard",
            expected_activity="parked",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_12_motorbike",
            split="held_out",
            category="synonym",
            text="Motorbike approaching the entry gatehouse.",
            expected_object_label="motorcycle",
            expected_zone_id="zone_entrance",
            expected_activity="approaching",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_13_blue_f150_idling",
            split="held_out",
            category="paraphrase",
            text="Dark blue Ford F150 idling outside main gate.",
            expected_object_label="truck",
            expected_color="blue",
            expected_vehicle_type="pickup truck",
            expected_zone_id="zone_entrance",
            expected_make_model="Ford F-150",
            expected_activity="idling",
        ),
        IndependentExtractionCase(
            case_id="ext_ho_14_crouched_figure",
            split="held_out",
            category="missing_attr",
            text="Shadowy person crouched behind restricted yard shed.",
            expected_object_label="person",
            expected_zone_id="zone_restricted_yard",
        ),
    ]

    scenario_cases = [
        IndependentScenarioCase(
            eval_id="ind_01_normal_daytime",
            title="Independent Normal Daytime Sweep",
            category="normal_daytime_activity",
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T11:00:00Z", "zone_id": "zone_entrance", "description": "Daytime security guard wearing high-visibility vest near gatehouse."},
                {"frame_index": 1, "timestamp_sec": 4.0, "wall_ts_utc": "2026-12-01T11:00:04Z", "zone_id": "zone_perimeter_north", "description": "Routine daytime patrol outside north perimeter fence."},
            ],
            expected_rule_ids=[],
        ),
        IndependentScenarioCase(
            eval_id="ind_02_authorized_loading_vehicle",
            title="Authorized Delivery Vehicle at Public Loading Bay",
            category="authorized_vehicle",
            prior_frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T08:30:00Z", "zone_id": "zone_loading_bay", "description": "Daytime: White Mercedes Sprinter delivery van unloading at cargo dock."},
            ],
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T13:15:00Z", "zone_id": "zone_loading_bay", "description": "Daytime: White Mercedes Sprinter delivery van parked at loading bay."},
            ],
            expected_rule_ids=[],
        ),
        IndependentScenarioCase(
            eval_id="ind_03_short_vehicle_stop",
            title="Short Vehicle Stop Under Dwell Threshold",
            category="short_vehicle_stop",
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T12:00:00Z", "zone_id": "zone_entrance", "description": "Daytime: Silver Toyota Camry stopped at gatehouse."},
                {"frame_index": 1, "timestamp_sec": 25.0, "wall_ts_utc": "2026-12-01T12:00:25Z", "zone_id": "zone_entrance", "description": "Daytime: Silver Toyota Camry leaving the main entrance."},
            ],
            expected_rule_ids=[],
        ),
        IndependentScenarioCase(
            eval_id="ind_04_two_similar_vehicles",
            title="Two Similar Pickups With Conflicting Colors",
            category="two_similar_vehicles",
            prior_frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T09:00:00Z", "zone_id": "zone_entrance", "description": "Daytime: Black Ford F-150 pickup truck passing main entrance."},
            ],
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T14:00:00Z", "zone_id": "zone_entrance", "description": "Daytime: Blue Ford F-150 pickup truck passing main entrance."},
            ],
            expected_rule_ids=[],
        ),
        IndependentScenarioCase(
            eval_id="ind_05_missing_telemetry",
            title="Patrol Without GPS Telemetry",
            category="missing_telemetry",
            include_telemetry=False,
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "zone_id": "zone_entrance", "description": "Daytime: Pedestrian walking past front gate."},
                {"frame_index": 1, "timestamp_sec": 6.0, "zone_id": None, "description": "Car traveling off-property without zone tag."},
            ],
            expected_rule_ids=[],
        ),
        IndependentScenarioCase(
            eval_id="ind_06_unknown_objects",
            title="Ambiguous Unknown Object Near Perimeter & Secure Yard",
            category="unknown_objects",
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "zone_id": "zone_perimeter_north", "description": "Unidentified shadow drifting along fence line."},
                {"frame_index": 1, "timestamp_sec": 5.0, "zone_id": "zone_restricted_yard", "description": "Unclear unidentified object near secure yard."},
            ],
            expected_rule_ids=[],
        ),
        IndependentScenarioCase(
            eval_id="ind_07_after_hours_activity",
            title="After-Hours Intrusion Confirmed by UTC Wall Clock",
            category="after_hours_activity",
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T23:15:00Z", "zone_id": "zone_perimeter_north", "description": "Black Honda Accord sedan parked along north perimeter."},
            ],
            expected_rule_ids=["RULE_AFTER_HOURS_ACTIVITY"],
        ),
        IndependentScenarioCase(
            eval_id="ind_08_genuine_repeat_visit",
            title="Genuine Repeat Visit Across Two Distinct Patrols (Garage)",
            category="genuine_repeat_visit",
            prior_frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T10:00:00Z", "zone_id": "zone_garage", "description": "Daytime: Red Ford Explorer SUV approaching garage."},
            ],
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T15:00:00Z", "zone_id": "zone_garage", "description": "Daytime: Red Ford Explorer SUV returning to garage."},
            ],
            expected_rule_ids=["RULE_REPEAT_ENTRY"],
        ),
        IndependentScenarioCase(
            eval_id="ind_10_entrance_repeat_excluded",
            title="Repeat Transit Vehicle at Main Entrance Excluded by Policy",
            category="entrance_repeat_excluded",
            prior_frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T10:00:00Z", "zone_id": "zone_entrance", "description": "Daytime: Red Ford Explorer SUV approaching main entrance."},
            ],
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T15:00:00Z", "zone_id": "zone_entrance", "description": "Daytime: Red Ford Explorer SUV returning to main entrance."},
            ],
            expected_rule_ids=[],
        ),
        IndependentScenarioCase(
            eval_id="ind_09_restricted_entry",
            split="dev",
            title="Unauthorized Pedestrian in Restricted Server Yard",
            category="restricted_zone_entry",
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-01T14:30:00Z", "zone_id": "zone_restricted_yard", "description": "Daytime: Individual wearing a black hoodie inside restricted server yard."},
                {"frame_index": 1, "timestamp_sec": 5.0, "wall_ts_utc": "2026-12-01T14:30:05Z", "zone_id": "zone_restricted_yard", "description": "Daytime: Individual wearing a black hoodie beside server yard door."},
            ],
            expected_rule_ids=["RULE_RESTRICTED_ZONE_ENTRY"],
        ),
        # Held-out scenario partition
        IndependentScenarioCase(
            eval_id="ind_ho_01_night_loitering",
            split="held_out",
            title="Held-Out Night Loitering Near North Perimeter",
            category="night_loitering",
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-02T23:30:00Z", "zone_id": "zone_perimeter_north", "description": "Nighttime: Person wearing grey jacket lingering near north perimeter fence."},
                {"frame_index": 1, "timestamp_sec": 90.0, "wall_ts_utc": "2026-12-02T23:31:30Z", "zone_id": "zone_perimeter_north", "description": "Nighttime: Same person still standing beside north perimeter fence."},
                {"frame_index": 2, "timestamp_sec": 180.0, "wall_ts_utc": "2026-12-02T23:33:00Z", "zone_id": "zone_perimeter_north", "description": "Nighttime: Person continues pacing along north perimeter fence."},
            ],
            expected_rule_ids=["RULE_AFTER_HOURS_ACTIVITY", "RULE_LOITERING"],
        ),
        IndependentScenarioCase(
            eval_id="ind_ho_02_authorized_courier",
            split="held_out",
            title="Held-Out Authorized Daytime Courier in Loading Bay",
            category="authorized_delivery",
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-02T11:15:00Z", "zone_id": "zone_loading_bay", "description": "Daytime: White delivery van reversing toward loading dock."},
                {"frame_index": 1, "timestamp_sec": 12.0, "wall_ts_utc": "2026-12-02T11:15:12Z", "zone_id": "zone_loading_bay", "description": "Daytime: White delivery van unloading and departing loading dock."},
            ],
            expected_rule_ids=[],
        ),
        IndependentScenarioCase(
            eval_id="ind_ho_03_missing_tel_night_unknown",
            split="held_out",
            title="Held-Out Unknown Motion Without Telemetry or Wall Clock",
            category="missing_telemetry_unknown",
            include_telemetry=False,
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "zone_id": None, "description": "Unidentified shape crossing courtyard in darkness."},
            ],
            expected_rule_ids=[],
        ),
        IndependentScenarioCase(
            eval_id="ind_ho_04_repeat_toyota_garage",
            split="held_out",
            title="Held-Out Cross-Patrol White Toyota Pickup Repeat Entry in Garage",
            category="genuine_repeat_visit",
            prior_frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-02T09:00:00Z", "zone_id": "zone_garage", "description": "Daytime: White Toyota Tacoma pickup parked inside parking garage."},
            ],
            frames=[
                {"frame_index": 0, "timestamp_sec": 0.0, "wall_ts_utc": "2026-12-02T13:30:00Z", "zone_id": "zone_garage", "description": "Daytime: White Toyota Tacoma pickup returning to parking garage."},
            ],
            expected_rule_ids=["RULE_REPEAT_ENTRY"],
        ),
    ]

    return {
        "version": "1.0",
        "extraction_cases": [c.model_dump() for c in extraction_cases],
        "scenario_cases": [s.model_dump() for s in scenario_cases],
    }


def save_independent_dataset(path: Path = INDEPENDENT_DATA_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = build_independent_dataset()
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _compute_extraction_split(
    split_name: str,
    cases: list[ExtractionCaseOutcome],
) -> ExtractionSplitMetrics:
    total = len(cases)
    obj_hits = sum(1 for c in cases if c.object_correct)
    zone_hits = sum(1 for c in cases if c.zone_correct)
    color_cases = [c for c in cases if c.color_correct is not None]
    vt_cases = [c for c in cases if c.vehicle_type_correct is not None]
    attr_cases = [c for c in cases if c.explicit_attr_correct is not None]
    return ExtractionSplitMetrics(
        split=split_name,
        total_cases=total,
        object_label_accuracy=round(obj_hits / total, 4) if total else 0.0,
        color_accuracy=_ratio_or_none(sum(1 for c in color_cases if c.color_correct), len(color_cases)),
        vehicle_type_accuracy=_ratio_or_none(sum(1 for c in vt_cases if c.vehicle_type_correct), len(vt_cases)),
        zone_accuracy=round(zone_hits / total, 4) if total else 0.0,
        explicit_attributes_accuracy=_ratio_or_none(
            sum(1 for c in attr_cases if c.explicit_attr_correct), len(attr_cases)
        ),
    )


def _compute_scenario_split(
    split_name: str,
    scenarios: list[IndependentScenarioOutcome],
) -> ScenarioSplitMetrics:
    tp = sum(s.tp for s in scenarios)
    fp = sum(s.fp for s in scenarios)
    fn = sum(s.fn for s in scenarios)
    prf = compute_prf(split_name, tp, fp, fn)
    return ScenarioSplitMetrics(
        split=split_name,
        total_cases=len(scenarios),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=prf.precision,
        recall=prf.recall,
        f1=prf.f1,
    )


def _ratio_or_none(matches: int, total: int) -> Optional[float]:
    return round(matches / total, 4) if total > 0 else None


def evaluate_independent_suite() -> IndependentEvaluationReport:
    """Measure extraction accuracy and alert precision/recall/F1/latency on independent inputs."""
    raw = build_independent_dataset()
    ext_cases = [IndependentExtractionCase.model_validate(c) for c in raw["extraction_cases"]]
    scen_cases = [IndependentScenarioCase.model_validate(s) for s in raw["scenario_cases"]]

    ext_outcomes: list[ExtractionCaseOutcome] = []
    obj_hits = 0
    color_hits = color_den = 0
    vt_hits = vt_den = 0
    zone_hits = 0
    attr_hits = attr_den = 0

    for case in ext_cases:
        obs_list = parse_frame_description(
            case.text,
            frame_id=f"{case.case_id}_f0",
            run_id=case.case_id,
            timestamp_sec=0.0,
            zone_hint=case.zone_hint,
        )
        obs = obs_list[0]
        obj_ok = obs.object_label == case.expected_object_label
        obj_hits += int(obj_ok)

        zone_ok = obs.zone_id == case.expected_zone_id
        zone_hits += int(zone_ok)

        c_ok: Optional[bool] = None
        if case.expected_color is not None:
            color_den += 1
            c_ok = (obs.color or "").lower() == case.expected_color.lower()
            color_hits += int(c_ok)

        vt_ok: Optional[bool] = None
        if case.expected_vehicle_type is not None:
            vt_den += 1
            vt_ok = (
                str(obs.attributes.get("vehicle_type") or "").lower()
                == case.expected_vehicle_type.lower()
            )
            vt_hits += int(vt_ok)

        exp_attr_checks: list[bool] = []
        if case.expected_clothing is not None:
            exp_attr_checks.append(
                case.expected_clothing.lower() in str(obs.attributes.get("clothing") or "").lower()
            )
        if case.expected_activity is not None:
            exp_attr_checks.append(
                str(obs.attributes.get("activity") or "").lower() == case.expected_activity.lower()
            )
        if case.expected_make_model is not None:
            exp_attr_checks.append(
                str(obs.vehicle_make_model or "").lower() == case.expected_make_model.lower()
            )

        a_ok: Optional[bool] = None
        if exp_attr_checks:
            attr_den += 1
            a_ok = all(exp_attr_checks)
            attr_hits += int(a_ok)

        ext_outcomes.append(
            ExtractionCaseOutcome(
                case_id=case.case_id,
                split=case.split,
                category=case.category,
                text=case.text,
                object_correct=obj_ok,
                color_correct=c_ok,
                vehicle_type_correct=vt_ok,
                zone_correct=zone_ok,
                explicit_attr_correct=a_ok,
                predicted_label=obs.object_label,
                predicted_color=obs.color,
                predicted_vehicle_type=obs.attributes.get("vehicle_type"),
                predicted_zone_id=obs.zone_id,
                predicted_attributes=obs.attributes,
            )
        )

    zone_manager = ZoneManager.from_yaml(PROJECT_ROOT / "backend" / "config" / "zones.yaml")
    rules = RulesRegistry.from_yaml(PROJECT_ROOT / "backend" / "config" / "rules.yaml")

    scen_outcomes: list[IndependentScenarioOutcome] = []
    latencies_ms: list[float] = []
    tot_tp = tot_fp = tot_fn = 0

    for sc in scen_cases:
        with tempfile.TemporaryDirectory() as tmp:
            repo = EventMemoryRepository(Path(tmp) / f"{sc.eval_id}.db")
            alert_engine = AlertEngine(repo, rules=rules)
            correlator = TemporalEventCorrelator(
                repo,
                zone_manager=zone_manager,
                alert_engine=alert_engine,
            )

            if sc.prior_frames:
                prior_scen = TextScenario(
                    scenario_id=f"{sc.eval_id}_prior",
                    title=f"{sc.title} (Prior)",
                    category=sc.category,
                    fps_simulated=1.0,
                    frames=[
                        TextScenarioFrame(
                            frame_index=f["frame_index"],
                            timestamp_sec=f["timestamp_sec"],
                            wall_ts_utc=datetime.fromisoformat(f["wall_ts_utc"].replace("Z", "+00:00"))
                            if f.get("wall_ts_utc")
                            else None,
                            zone_id=f.get("zone_id"),
                            description=f["description"],
                        )
                        for f in sc.prior_frames
                    ],
                )
                prior_tel = (
                    [
                        TelemetrySample(
                            run_id=f"run_{sc.eval_id}_prior",
                            timestamp_sec=float(fr.timestamp_sec),
                            lat=12.9716,
                            lon=77.5946,
                            alt_m=30.0,
                            camera_zone_hint=fr.zone_id,
                            data_origin="simulated_telemetry",
                        )
                        for fr in prior_scen.frames
                    ]
                    if sc.include_telemetry
                    else None
                )
                p_ing = ingest_text_scenario(
                    repo,
                    prior_scen,
                    run_id=f"run_{sc.eval_id}_prior",
                    telemetry_samples=prior_tel,
                )
                correlator.process_observations(p_ing.observations)

            target_rid = f"run_{sc.eval_id}"
            target_scen = TextScenario(
                scenario_id=sc.eval_id,
                title=sc.title,
                category=sc.category,
                fps_simulated=1.0,
                frames=[
                    TextScenarioFrame(
                        frame_index=f["frame_index"],
                        timestamp_sec=f["timestamp_sec"],
                        wall_ts_utc=datetime.fromisoformat(f["wall_ts_utc"].replace("Z", "+00:00"))
                        if f.get("wall_ts_utc")
                        else None,
                        zone_id=f.get("zone_id"),
                        description=f["description"],
                    )
                    for f in sc.frames
                ],
            )
            tel = (
                [
                    TelemetrySample(
                        run_id=target_rid,
                        timestamp_sec=float(fr.timestamp_sec),
                        lat=12.9716,
                        lon=77.5946,
                        alt_m=30.0,
                        camera_zone_hint=fr.zone_id,
                        data_origin="simulated_telemetry",
                    )
                    for fr in target_scen.frames
                ]
                if sc.include_telemetry
                else None
            )
            t_ing = ingest_text_scenario(repo, target_scen, run_id=target_rid, telemetry_samples=tel)

            t0 = time.perf_counter()
            corr = correlator.process_observations(t_ing.observations)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(round(elapsed_ms, 3))

            pred_rules = sorted({a.rule_id for a in corr.alerts_created})
            exp_set = set(sc.expected_rule_ids)
            pred_set = set(pred_rules)
            tp = len(exp_set & pred_set)
            fp = len(pred_set - exp_set)
            fn = len(exp_set - pred_set)
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn

            id_flags = [
                cm.is_identity_verified
                for evt in corr.events
                for cm in evt.dna.candidate_matches
            ]

            scen_outcomes.append(
                IndependentScenarioOutcome(
                    eval_id=sc.eval_id,
                    split=sc.split,
                    title=sc.title,
                    category=sc.category,
                    expected_rules=sorted(sc.expected_rule_ids),
                    predicted_rules=pred_rules,
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    alert_latency_ms=round(elapsed_ms, 3),
                    is_identity_verified_flags=id_flags,
                )
            )

    agg = compute_prf("INDEPENDENT_OVERALL", tot_tp, tot_fp, tot_fn)
    dev_ext = _compute_extraction_split("dev", [c for c in ext_outcomes if c.split == "dev"])
    held_out_ext = _compute_extraction_split("held_out", [c for c in ext_outcomes if c.split == "held_out"])
    dev_scen = _compute_scenario_split("dev", [s for s in scen_outcomes if s.split == "dev"])
    held_out_scen = _compute_scenario_split("held_out", [s for s in scen_outcomes if s.split == "held_out"])

    return IndependentEvaluationReport(
        extraction_total_cases=len(ext_cases),
        object_label_accuracy=round(obj_hits / len(ext_cases), 4),
        color_accuracy=_ratio_or_none(color_hits, color_den),
        vehicle_type_accuracy=_ratio_or_none(vt_hits, vt_den),
        zone_accuracy=round(zone_hits / len(ext_cases), 4),
        explicit_attributes_accuracy=_ratio_or_none(attr_hits, attr_den),
        dev_extraction=dev_ext,
        held_out_extraction=held_out_ext,
        extraction_cases=ext_outcomes,
        scenario_total_cases=len(scen_cases),
        alert_precision=agg.precision,
        alert_recall=agg.recall,
        alert_f1=agg.f1,
        dev_scenarios=dev_scen,
        held_out_scenarios=held_out_scen,
        alert_latency_stats=compute_latency_stats(latencies_ms),
        scenarios=scen_outcomes,
    )


def save_independent_evaluation_results(
    report: IndependentEvaluationReport,
    output_dir: Path = RESULTS_DIR,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    save_independent_dataset(INDEPENDENT_DATA_PATH)
    json_path = output_dir / "independent_evaluation.json"
    ext_csv = output_dir / "independent_extraction.csv"
    splits_csv = output_dir / "independent_extraction_splits.csv"
    scen_csv = output_dir / "independent_scenarios.csv"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    with ext_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "case_id",
                "split",
                "category",
                "text",
                "object_correct",
                "color_correct",
                "vehicle_type_correct",
                "zone_correct",
                "explicit_attr_correct",
                "predicted_label",
                "predicted_color",
                "predicted_vehicle_type",
                "predicted_zone_id",
            ],
        )
        writer.writeheader()
        for c in report.extraction_cases:
            writer.writerow(
                {
                    "case_id": c.case_id,
                    "split": c.split,
                    "category": c.category,
                    "text": c.text,
                    "object_correct": c.object_correct,
                    "color_correct": c.color_correct,
                    "vehicle_type_correct": c.vehicle_type_correct,
                    "zone_correct": c.zone_correct,
                    "explicit_attr_correct": c.explicit_attr_correct,
                    "predicted_label": c.predicted_label,
                    "predicted_color": c.predicted_color or "",
                    "predicted_vehicle_type": c.predicted_vehicle_type or "",
                    "predicted_zone_id": c.predicted_zone_id or "",
                }
            )

    with splits_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "split",
                "total_cases",
                "object_label_accuracy",
                "color_accuracy",
                "vehicle_type_accuracy",
                "zone_accuracy",
                "explicit_attributes_accuracy",
            ],
        )
        writer.writeheader()
        for sm in (report.dev_extraction, report.held_out_extraction):
            writer.writerow(sm.model_dump())

    with scen_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "eval_id",
                "split",
                "category",
                "expected_rules",
                "predicted_rules",
                "tp",
                "fp",
                "fn",
                "alert_latency_ms",
            ],
        )
        writer.writeheader()
        for s in report.scenarios:
            writer.writerow(
                {
                    "eval_id": s.eval_id,
                    "split": s.split,
                    "category": s.category,
                    "expected_rules": ";".join(s.expected_rules),
                    "predicted_rules": ";".join(s.predicted_rules),
                    "tp": s.tp,
                    "fp": s.fp,
                    "fn": s.fn,
                    "alert_latency_ms": s.alert_latency_ms,
                }
            )

    return {
        "json": json_path,
        "extraction_csv": ext_csv,
        "splits_csv": splits_csv,
        "scenarios_csv": scen_csv,
    }


if __name__ == "__main__":
    rep = evaluate_independent_suite()
    paths = save_independent_evaluation_results(rep)
    print(
        f"Extraction Overall ({rep.extraction_total_cases}): "
        f"obj={rep.object_label_accuracy} color={rep.color_accuracy} "
        f"vtype={rep.vehicle_type_accuracy} zone={rep.zone_accuracy} attrs={rep.explicit_attributes_accuracy}"
    )
    print(
        f"  dev ({rep.dev_extraction.total_cases}): obj={rep.dev_extraction.object_label_accuracy} "
        f"color={rep.dev_extraction.color_accuracy} vtype={rep.dev_extraction.vehicle_type_accuracy} "
        f"zone={rep.dev_extraction.zone_accuracy} attrs={rep.dev_extraction.explicit_attributes_accuracy}"
    )
    print(
        f"  held_out ({rep.held_out_extraction.total_cases}): obj={rep.held_out_extraction.object_label_accuracy} "
        f"color={rep.held_out_extraction.color_accuracy} vtype={rep.held_out_extraction.vehicle_type_accuracy} "
        f"zone={rep.held_out_extraction.zone_accuracy} attrs={rep.held_out_extraction.explicit_attributes_accuracy}"
    )
    print(
        f"Scenarios Overall ({rep.scenario_total_cases}): "
        f"P={rep.alert_precision} R={rep.alert_recall} F1={rep.alert_f1} "
        f"| dev F1={rep.dev_scenarios.f1} | held_out F1={rep.held_out_scenarios.f1} "
        f"| lat_med={rep.alert_latency_stats.median_ms}ms lat_p95={rep.alert_latency_stats.p95_ms}ms"
    )
    print("Saved:", {k: str(v) for k, v in paths.items()})
