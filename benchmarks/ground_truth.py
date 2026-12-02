"""Reproducible labelled ground-truth dataset builder and validator for SKYTRACE evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from backend.app.config import PROJECT_ROOT
from backend.app.schemas import AlertSeverity

RuleId = Literal[
    "RULE_RESTRICTED_ZONE_ENTRY",
    "RULE_LOITERING",
    "RULE_AFTER_HOURS_ACTIVITY",
    "RULE_REPEAT_ENTRY",
]

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "simulated" / "ground_truth_dataset.json"

EvaluationCategory = Literal[
    "normal_patrol",
    "restricted_zone_entry",
    "loitering",
    "after_hours_activity",
    "repeat_entry",
    "intra_run_departure_return",
    "public_zone_excluded",
    "entrance_zone_excluded",
    "authorized_delivery",
    "stale_telemetry",
    "unknown_object",
    "missing_telemetry",
    "incomplete_frame_data",
    "repeated_observations_without_duplicate_alerts",
    "similar_but_non_identical_vehicles",
    "visual_restricted_loiter",
]


class ExpectedAlertSpec(BaseModel):
    """Ground-truth expectation for a single unique security alert condition."""

    rule_id: RuleId
    zone_id: str
    severity: AlertSeverity
    expected_object_class: Optional[str] = None
    expected_frame_indices: list[int] = Field(default_factory=list)
    expect_duplicate_suppression: bool = False
    min_suppressed_duplicates: int = Field(default=0, ge=0)


class InlineFrameSpec(BaseModel):
    """Inline synthetic frame specification for standalone evaluation scenarios."""

    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    wall_ts_utc: Optional[str] = None
    zone_id: Optional[str] = None
    description: str
    source_mode: Literal["text", "visual_synthetic"] = "text"
    object_label: Optional[str] = None
    bbox: Optional[list[float]] = None
    confidence: Optional[float] = None
    tracker_id: Optional[int] = None


class ScenarioGroundTruth(BaseModel):
    """Single labeled evaluation scenario with explicit ground-truth vs uncertainty rules."""

    eval_id: str
    title: str
    categories: list[EvaluationCategory]
    scenario_file: Optional[str] = None
    prior_scenario_files: list[str] = Field(default_factory=list)
    inline_frames: list[InlineFrameSpec] = Field(default_factory=list)
    prior_inline_frames: list[InlineFrameSpec] = Field(default_factory=list)
    include_telemetry: bool = True
    stale_telemetry_gap: bool = False
    expected_event_types: list[str] = Field(default_factory=list)
    expected_alerts: list[ExpectedAlertSpec] = Field(default_factory=list)
    expected_source_frame_indices: list[int] = Field(default_factory=list)
    expected_non_alert_conditions: list[str] = Field(default_factory=list)
    uncertainty_conditions: list[str] = Field(default_factory=list)
    require_unverified_entity_flag: bool = False
    notes: str = ""


class GroundTruthDataset(BaseModel):
    """Versioned collection of ground-truth scenarios isolated from system predictions."""

    dataset_version: str = "1.0"
    description: str
    identity_policy: str
    scenarios: list[ScenarioGroundTruth]


def build_default_ground_truth_dataset() -> GroundTruthDataset:
    """Construct the canonical labeled evaluation dataset covering all Milestone 9 categories."""
    scenarios = [
        ScenarioGroundTruth(
            eval_id="gt_01_normal_daytime",
            title="Normal Daytime Patrol",
            categories=["normal_patrol"],
            scenario_file="01_normal_daytime_patrol.json",
            expected_event_types=["patrol_observation"],
            expected_alerts=[],
            expected_source_frame_indices=[0, 1, 2],
            expected_non_alert_conditions=[
                "Routine daytime workers at main entrance and loading bay must trigger zero alerts.",
                "Daytime keyword must not trigger RULE_AFTER_HOURS_ACTIVITY.",
            ],
            uncertainty_conditions=[
                "text_simulated_input",
                "No confirmed physical identity across separate workers in frames 0 and 2.",
            ],
            notes="Baseline normal daytime sweep verifying zero false alarms.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_02_vehicle_transit",
            title="Vehicle Entering and Leaving Monitored Entrance",
            categories=["normal_patrol"],
            scenario_file="02_vehicle_entering_leaving.json",
            expected_event_types=["patrol_observation"],
            expected_alerts=[],
            expected_source_frame_indices=[0, 1, 2],
            expected_non_alert_conditions=[
                "Short 4-second vehicle transit across monitored entrance must not trigger RULE_LOITERING.",
                "Daytime keyword must not trigger RULE_AFTER_HOURS_ACTIVITY.",
            ],
            uncertainty_conditions=["text_simulated_input"],
            notes="Normal brief transit of a Silver Toyota Camry through zone_entrance.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_03_vehicle_short_stay",
            title="Vehicle Remaining Briefly Near Entrance (Sub-Threshold Dwell)",
            categories=["normal_patrol"],
            scenario_file="03_vehicle_remaining_entrance.json",
            expected_event_types=["stationary_presence", "patrol_observation"],
            expected_alerts=[],
            expected_source_frame_indices=[0, 1, 2, 3],
            expected_non_alert_conditions=[
                "20s stationary entrance stay is below 180s loitering threshold and must not trigger RULE_LOITERING.",
                "Missing wall clock with no night indicator must not trigger RULE_AFTER_HOURS_ACTIVITY.",
            ],
            uncertainty_conditions=["text_simulated_input"],
            notes="Negative loitering control scenario.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_04_restricted_zone_entry",
            title="Person Approaching Restricted Server Yard",
            categories=[
                "restricted_zone_entry",
                "repeated_observations_without_duplicate_alerts",
            ],
            scenario_file="04_person_approaching_restricted.json",
            expected_event_types=["restricted_zone_activity"],
            expected_alerts=[
                ExpectedAlertSpec(
                    rule_id="RULE_RESTRICTED_ZONE_ENTRY",
                    zone_id="zone_restricted_yard",
                    severity="high",
                    expected_object_class="person",
                    expected_frame_indices=[0, 1, 2],
                    expect_duplicate_suppression=True,
                    min_suppressed_duplicates=2,
                )
            ],
            expected_source_frame_indices=[0, 1, 2],
            expected_non_alert_conditions=[
                "12s restricted-area dwell is below 180s and must not trigger RULE_LOITERING.",
                "Three consecutive observations of the same restricted entry must yield one alert plus cooldown suppression.",
            ],
            uncertainty_conditions=[
                "text_simulated_input",
                "Person description provides clothing hint (dark hoodie) without biometric or confirmed identity.",
            ],
            notes="Verifies restricted-zone trigger, frame provenance, and duplicate suppression.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_05_repeat_entry_cross_patrol",
            title="Repeated Similar Vehicle Across Two Patrols (Black Ford F-150 in Garage)",
            categories=["repeat_entry"],
            prior_scenario_files=["05_repeated_similar_vehicle.json"],
            inline_frames=[
                InlineFrameSpec(
                    frame_index=0,
                    timestamp_sec=0.0,
                    wall_ts_utc="2026-12-01T14:00:00Z",
                    zone_id="zone_garage",
                    description="Daytime: Black Ford F-150 pickup truck parked in the garage.",
                ),
                InlineFrameSpec(
                    frame_index=1,
                    timestamp_sec=4.0,
                    wall_ts_utc="2026-12-01T14:00:04Z",
                    zone_id="zone_garage",
                    description="Daytime: Black pickup truck idling in the garage.",
                ),
            ],
            expected_event_types=["stationary_presence"],
            expected_alerts=[
                ExpectedAlertSpec(
                    rule_id="RULE_REPEAT_ENTRY",
                    zone_id="zone_garage",
                    severity="medium",
                    expected_object_class="truck",
                    expected_frame_indices=[0, 1],
                )
            ],
            expected_source_frame_indices=[0, 1],
            expected_non_alert_conditions=[
                "4s dwell in Patrol B must not trigger RULE_LOITERING.",
                "Must never report confirmed physical vehicle identity across patrols.",
            ],
            uncertainty_conditions=[
                "text_simulated_input",
                "unverified_entity_identity",
                "Cross-patrol match is candidate historical similarity only (is_identity_verified=False).",
            ],
            require_unverified_entity_flag=True,
            notes="Evaluates Patrol B in zone_garage after ingesting Patrol A (05_repeated_similar_vehicle.json).",
        ),
        ScenarioGroundTruth(
            eval_id="gt_06_nighttime_activity",
            title="Nighttime Perimeter Activity (Motorcycle + Person)",
            categories=["after_hours_activity"],
            scenario_file="06_nighttime_activity.json",
            expected_event_types=["patrol_observation"],
            expected_alerts=[
                ExpectedAlertSpec(
                    rule_id="RULE_AFTER_HOURS_ACTIVITY",
                    zone_id="zone_perimeter_north",
                    severity="high",
                    expected_object_class="motorcycle",
                    expected_frame_indices=[0],
                ),
                ExpectedAlertSpec(
                    rule_id="RULE_AFTER_HOURS_ACTIVITY",
                    zone_id="zone_perimeter_north",
                    severity="high",
                    expected_object_class="person",
                    expected_frame_indices=[1],
                ),
            ],
            expected_source_frame_indices=[0, 1],
            expected_non_alert_conditions=[
                "Monitored perimeter is not a restricted zone and must not trigger RULE_RESTRICTED_ZONE_ENTRY.",
            ],
            uncertainty_conditions=[
                "text_simulated_input",
                "Nighttime lighting inferred from explicit text ('Nighttime', 'darkness') without UTC wall clock.",
            ],
            notes="Checks after-hours triggering across distinct object classes in monitored perimeter.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_07_unknown_object",
            title="Unknown Object & Ambiguous Silhouette Observation",
            categories=["unknown_object"],
            scenario_file="07_unknown_object_observation.json",
            expected_event_types=["unknown_observation"],
            expected_alerts=[],
            expected_source_frame_indices=[0, 1],
            expected_non_alert_conditions=[
                "Unknown object near restricted zone must not trigger high-certainty intrusion alerts.",
                "Ambiguous 'dusk' silhouette must not trigger confirmed after-hours alert.",
            ],
            uncertainty_conditions=[
                "unknown_object_present",
                "degraded evidence quality expected",
            ],
            notes="Ensures conservative handling of unidentified objects.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_08_incomplete_frame_info",
            title="Missing/Empty Description and Unassigned Location",
            categories=["incomplete_frame_data"],
            scenario_file="08_incomplete_frame_info.json",
            expected_event_types=["unknown_observation", "patrol_observation"],
            expected_alerts=[],
            expected_source_frame_indices=[0, 1, 2],
            expected_non_alert_conditions=[
                "Empty text, missing zone_id, and glare-obscured unclear shape must not invent locations or emit alerts.",
            ],
            uncertainty_conditions=[
                "missing_location",
                "unknown_object_present",
                "degraded evidence quality expected",
            ],
            notes="Tests graceful degradation on missing/obscured frame info.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_09_vehicle_loitering_entrance",
            title="Extended Vehicle Loitering Near Main Entrance",
            categories=[
                "loitering",
                "repeated_observations_without_duplicate_alerts",
            ],
            scenario_file="09_vehicle_loitering_entrance.json",
            expected_event_types=["stationary_presence"],
            expected_alerts=[
                ExpectedAlertSpec(
                    rule_id="RULE_LOITERING",
                    zone_id="zone_entrance",
                    severity="medium",
                    expected_object_class="truck",
                    expected_frame_indices=[0, 1, 2, 3, 4],
                    expect_duplicate_suppression=True,
                    min_suppressed_duplicates=1,
                )
            ],
            expected_source_frame_indices=[0, 1, 2, 3, 4],
            expected_non_alert_conditions=[
                "Same truck dwelling continuously in one patrol must emit a single RULE_LOITERING alert and suppress t=220s duplicate.",
                "Daytime 10:00 UTC patrol must not trigger RULE_AFTER_HOURS_ACTIVITY.",
                "Continuous slow-FPS stationary dwell within a single patrol is not true cross-patrol repeat entry.",
            ],
            uncertainty_conditions=[
                "text_simulated_input",
                "Continuous slow-FPS stationary dwell requires departure evidence before increment of visit_count.",
            ],
            notes="Tests extended loitering >=180s and cooldown deduplication without false repeat entry.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_10_missing_telemetry",
            title="Missing Drone Telemetry & Unassigned Zone",
            categories=["missing_telemetry"],
            include_telemetry=False,
            inline_frames=[
                InlineFrameSpec(
                    frame_index=0,
                    timestamp_sec=0.0,
                    zone_id="zone_entrance",
                    description="Daytime: Person walking past the main entrance.",
                ),
                InlineFrameSpec(
                    frame_index=1,
                    timestamp_sec=10.0,
                    zone_id=None,
                    description="Vehicle passing outside fence with no GPS telemetry lock.",
                ),
            ],
            expected_event_types=["patrol_observation"],
            expected_alerts=[],
            expected_source_frame_indices=[0, 1],
            expected_non_alert_conditions=[
                "Missing telemetry must not cause invented coordinates or false restricted-zone alerts.",
            ],
            uncertainty_conditions=[
                "missing_telemetry",
                "missing_location",
            ],
            notes="Verifies telemetry_quality='missing' preservation and zero invented coordinates.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_11_similar_non_identical_vehicles",
            title="Similar Vehicle Category With Conflicting Attributes Across Patrols",
            categories=["similar_but_non_identical_vehicles"],
            prior_scenario_files=["05_repeated_similar_vehicle.json"],
            inline_frames=[
                InlineFrameSpec(
                    frame_index=0,
                    timestamp_sec=0.0,
                    zone_id="zone_entrance",
                    description="Daytime: White Ford F-150 pickup truck parked near the main entrance.",
                ),
                InlineFrameSpec(
                    frame_index=1,
                    timestamp_sec=4.0,
                    zone_id="zone_entrance",
                    description="Daytime: White Ford F-150 pickup truck departing the main entrance.",
                ),
            ],
            expected_event_types=["stationary_presence"],
            expected_alerts=[],
            expected_source_frame_indices=[0, 1],
            expected_non_alert_conditions=[
                "Black Ford F-150 in Patrol A vs White Ford F-150 in Patrol B share make/model but conflict in color; must NOT trigger RULE_REPEAT_ENTRY.",
            ],
            uncertainty_conditions=[
                "text_simulated_input",
                "Conflicting color attribute blocks erroneous cross-patrol entity linking.",
            ],
            notes="Hard negative test for cross-patrol entity attribute contradiction.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_12_visual_restricted_loiter",
            title="Synthetic Visual Stream: Restricted Zone Entry & Loitering",
            categories=[
                "visual_restricted_loiter",
                "restricted_zone_entry",
                "loitering",
                "repeated_observations_without_duplicate_alerts",
            ],
            inline_frames=[
                InlineFrameSpec(
                    frame_index=0,
                    timestamp_sec=0.0,
                    wall_ts_utc="2026-12-01T14:00:00Z",
                    description="Visual track 7 person inside restricted yard bbox",
                    source_mode="visual_synthetic",
                    object_label="person",
                    bbox=[0.12, 0.22, 0.22, 0.52],
                    confidence=0.91,
                    tracker_id=7,
                ),
                InlineFrameSpec(
                    frame_index=1,
                    timestamp_sec=95.0,
                    wall_ts_utc="2026-12-01T14:01:35Z",
                    description="Visual track 7 person stationary inside restricted yard bbox",
                    source_mode="visual_synthetic",
                    object_label="person",
                    bbox=[0.13, 0.22, 0.23, 0.52],
                    confidence=0.89,
                    tracker_id=7,
                ),
                InlineFrameSpec(
                    frame_index=2,
                    timestamp_sec=190.0,
                    wall_ts_utc="2026-12-01T14:03:10Z",
                    description="Visual track 7 person dwelling >=180s inside restricted yard bbox",
                    source_mode="visual_synthetic",
                    object_label="person",
                    bbox=[0.12, 0.23, 0.22, 0.53],
                    confidence=0.92,
                    tracker_id=7,
                ),
            ],
            expected_event_types=["restricted_zone_activity"],
            expected_alerts=[
                ExpectedAlertSpec(
                    rule_id="RULE_RESTRICTED_ZONE_ENTRY",
                    zone_id="zone_restricted_yard",
                    severity="high",
                    expected_object_class="person",
                    expected_frame_indices=[0],
                    expect_duplicate_suppression=True,
                    min_suppressed_duplicates=1,
                ),
                ExpectedAlertSpec(
                    rule_id="RULE_LOITERING",
                    zone_id="zone_restricted_yard",
                    severity="medium",
                    expected_object_class="person",
                    expected_frame_indices=[0, 1, 2],
                ),
            ],
            expected_source_frame_indices=[0, 1, 2],
            expected_non_alert_conditions=[
                "14:00 UTC patrol must not trigger RULE_AFTER_HOURS_ACTIVITY.",
                "High-confidence visual track emits RULE_RESTRICTED_ZONE_ENTRY once and RULE_LOITERING once.",
            ],
            uncertainty_conditions=[
                "Synthetic geometric bounding box inputs (no real YOLO inference claimed).",
            ],
            notes="Evaluates visual geometric zone polygon + displacement loitering path.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_13_intra_run_departure_return",
            title="Intra-Run Departure Followed by Return to Garage",
            categories=["repeat_entry", "intra_run_departure_return"],
            inline_frames=[
                InlineFrameSpec(
                    frame_index=0,
                    timestamp_sec=0.0,
                    wall_ts_utc="2026-12-01T11:00:00Z",
                    zone_id="zone_garage",
                    description="Daytime: Silver Honda Civic sedan entering the garage.",
                ),
                InlineFrameSpec(
                    frame_index=1,
                    timestamp_sec=10.0,
                    wall_ts_utc="2026-12-01T11:00:10Z",
                    zone_id="zone_garage",
                    description="Daytime: Silver Honda Civic sedan leaving the garage.",
                ),
                InlineFrameSpec(
                    frame_index=2,
                    timestamp_sec=75.0,
                    wall_ts_utc="2026-12-01T11:01:15Z",
                    zone_id="zone_garage",
                    description="Daytime: Silver Honda Civic sedan approaching the garage.",
                ),
            ],
            expected_event_types=["patrol_observation"],
            expected_alerts=[
                ExpectedAlertSpec(
                    rule_id="RULE_REPEAT_ENTRY",
                    zone_id="zone_garage",
                    severity="medium",
                    expected_object_class="car",
                    expected_frame_indices=[0, 1, 2],
                )
            ],
            expected_source_frame_indices=[0, 1, 2],
            expected_non_alert_conditions=[
                "75s total span is below 180s loitering threshold.",
                "Requires genuine departure evidence ('leaving') before counting second visit.",
            ],
            uncertainty_conditions=[
                "text_simulated_input",
                "unverified_entity_identity",
            ],
            require_unverified_entity_flag=True,
            notes="Verifies Milestone 8.1 intra-run departure + return semantics.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_14_public_zone_repeat_excluded",
            title="Cross-Patrol Routine Delivery Van in Public Loading Bay",
            categories=["normal_patrol", "public_zone_excluded"],
            prior_inline_frames=[
                InlineFrameSpec(
                    frame_index=0,
                    timestamp_sec=0.0,
                    wall_ts_utc="2026-12-01T09:00:00Z",
                    zone_id="zone_loading_bay",
                    description="Daytime: White delivery van parked at the loading bay.",
                ),
            ],
            inline_frames=[
                InlineFrameSpec(
                    frame_index=0,
                    timestamp_sec=0.0,
                    wall_ts_utc="2026-12-01T13:00:00Z",
                    zone_id="zone_loading_bay",
                    description="Daytime: White delivery van parked at the loading bay.",
                ),
            ],
            expected_event_types=["patrol_observation"],
            expected_alerts=[],
            expected_source_frame_indices=[0],
            expected_non_alert_conditions=[
                "zone_loading_bay has restriction_level='public' and is excluded from RULE_REPEAT_ENTRY.",
            ],
            uncertainty_conditions=["text_simulated_input"],
            notes="Verifies Milestone 8.1 security-context exclusion of public loading bay.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_15_entrance_repeat_excluded",
            title="Cross-Patrol Similar Vehicle in Entrance Excluded by Zone Policy",
            categories=["normal_patrol", "entrance_zone_excluded"],
            prior_scenario_files=["05_repeated_similar_vehicle.json"],
            scenario_file="05b_repeated_similar_vehicle_followup.json",
            expected_event_types=["stationary_presence"],
            expected_alerts=[],
            expected_source_frame_indices=[0, 1],
            expected_non_alert_conditions=[
                "zone_entrance policy sets repeat_entry=false and must not emit RULE_REPEAT_ENTRY.",
            ],
            uncertainty_conditions=[
                "text_simulated_input",
                "unverified_entity_identity",
            ],
            require_unverified_entity_flag=True,
            notes="Verifies zone_entrance repeat_entry=false policy exclusion using 05 -> 05b scenarios.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_16_night_loitering",
            title="Night Loitering at Main Gate (300s Policy Threshold)",
            categories=["loitering", "after_hours_activity"],
            scenario_file="01_night_loiter.yaml",
            expected_event_types=["stationary_presence"],
            expected_alerts=[
                ExpectedAlertSpec(
                    rule_id="RULE_LOITERING",
                    zone_id="zone_entrance",
                    severity="high",
                    expected_object_class="person",
                    expected_frame_indices=[0, 1, 2, 3],
                    expect_duplicate_suppression=False,
                    min_suppressed_duplicates=0,
                )
            ],
            expected_source_frame_indices=[0, 1, 2, 3],
            uncertainty_conditions=["text_simulated_input", "unverified_entity_identity"],
            notes="Canonical night loiter YAML scenario (00:01-00:06 IST, inclusive 300s threshold -> HIGH RULE_LOITERING).",
        ),
        ScenarioGroundTruth(
            eval_id="gt_17_midnight_wrap_after_hours",
            title="Midnight-Wrapping After-Hours Perimeter Activity",
            categories=["after_hours_activity", "repeated_observations_without_duplicate_alerts"],
            inline_frames=[
                InlineFrameSpec(
                    frame_index=0,
                    timestamp_sec=0.0,
                    wall_ts_utc="2026-03-01T23:59:40Z",
                    zone_id="zone_perimeter_north",
                    description="Frame 1: Person walking along north perimeter fence.",
                ),
                InlineFrameSpec(
                    frame_index=1,
                    timestamp_sec=35.0,
                    wall_ts_utc="2026-03-02T00:00:15Z",
                    zone_id="zone_perimeter_north",
                    description="Frame 2: Person continues walking along north perimeter fence.",
                ),
            ],
            expected_event_types=["patrol_observation"],
            expected_alerts=[
                ExpectedAlertSpec(
                    rule_id="RULE_AFTER_HOURS_ACTIVITY",
                    zone_id="zone_perimeter_north",
                    severity="high",
                    expected_object_class="person",
                    expected_frame_indices=[0, 1],
                    expect_duplicate_suppression=True,
                    min_suppressed_duplicates=1,
                )
            ],
            expected_source_frame_indices=[0, 1],
            notes="Tests 22:00..06:00 midnight wrap (23:57 UTC -> 00:03 UTC) with duplicate suppression across frames.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_18_authorized_delivery",
            title="Authorized Daytime Commercial Delivery in Loading Bay",
            categories=["normal_patrol", "authorized_delivery", "public_zone_excluded"],
            inline_frames=[
                InlineFrameSpec(
                    frame_index=0,
                    timestamp_sec=0.0,
                    wall_ts_utc="2026-03-02T10:30:00Z",
                    zone_id="zone_loading_bay",
                    description="Frame 1: White commercial box truck entering loading bay for scheduled delivery.",
                ),
                InlineFrameSpec(
                    frame_index=1,
                    timestamp_sec=10.0,
                    wall_ts_utc="2026-03-02T10:30:10Z",
                    zone_id="zone_loading_bay",
                    description="Frame 2: White box truck stopped briefly at loading bay.",
                ),
            ],
            expected_event_types=["stationary_presence"],
            expected_alerts=[],
            expected_source_frame_indices=[0, 1],
            expected_non_alert_conditions=[
                "Daytime commercial delivery in public zone_loading_bay must emit zero alerts.",
            ],
            notes="Negative control: routine daytime commercial vehicle activity in public loading dock.",
        ),
        ScenarioGroundTruth(
            eval_id="gt_19_stale_telemetry_gap",
            title="Stale Telemetry / Sync Gap Degraded Observation",
            categories=["normal_patrol", "stale_telemetry"],
            stale_telemetry_gap=True,
            inline_frames=[
                InlineFrameSpec(
                    frame_index=0,
                    timestamp_sec=15.0,
                    wall_ts_utc="2026-03-02T11:00:15Z",
                    zone_id="zone_entrance",
                    description="Frame 1: Silver sedan driving past entrance while telemetry is stale.",
                ),
                InlineFrameSpec(
                    frame_index=1,
                    timestamp_sec=25.0,
                    wall_ts_utc="2026-03-02T11:00:25Z",
                    zone_id="zone_entrance",
                    description="Frame 2: Silver sedan leaving entrance.",
                ),
            ],
            expected_event_types=["patrol_observation"],
            expected_alerts=[],
            expected_source_frame_indices=[0, 1],
            expected_non_alert_conditions=[
                "Stale telemetry beyond max_sync_delta_sec preserves telemetry degradation without false alerts.",
            ],
            uncertainty_conditions=["missing_or_stale_telemetry"],
            notes="Telemetry stops at t=0s while observations occur at t=15s..25s (>2s sync limit).",
        ),
    ]

    return GroundTruthDataset(
        dataset_version="1.0",
        description=(
            "SKYTRACE Milestone 9 labelled evaluation dataset covering normal patrol, "
            "restricted-zone entry, loitering, after-hours activity, repeat entry, unknown objects, "
            "missing telemetry, incomplete frame data, duplicate suppression, similar non-identical vehicles, "
            "and synthetic visual-mode observations."
        ),
        identity_policy=(
            "Ground truth never treats cross-patrol similarity matches as confirmed physical identity "
            "(is_identity_verified remains False)."
        ),
        scenarios=scenarios,
    )


def save_ground_truth_dataset(path: Path = DEFAULT_DATASET_PATH) -> Path:
    """Serialize the canonical ground-truth dataset to JSON."""
    dataset = build_default_ground_truth_dataset()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dataset.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_ground_truth_dataset(path: Path = DEFAULT_DATASET_PATH) -> GroundTruthDataset:
    """Load and validate a ground-truth evaluation dataset JSON file."""
    if not path.exists():
        return build_default_ground_truth_dataset()
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    return GroundTruthDataset.model_validate(raw)


if __name__ == "__main__":
    out = save_ground_truth_dataset()
    ds = load_ground_truth_dataset(out)
    print(f"Saved ground truth dataset ({len(ds.scenarios)} scenarios) -> {out}")
