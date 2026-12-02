"""Controlled ablation study measuring alert precision, recall, and noise vs disabled defenses.

All variants execute against the exact same labelled ground-truth dataset and matching criteria
used by benchmarks/evaluate_events.py.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from backend.app.alerts.engine import RulesRegistry
from backend.app.config import PROJECT_ROOT
from backend.app.event_engine.entity_tracker import EntityTracker
from backend.app.event_engine.zone_manager import ZoneManager, ZonePolicy
from benchmarks.evaluate_events import EventEvaluationReport, evaluate_ground_truth_dataset
from benchmarks.ground_truth import GroundTruthDataset, build_default_ground_truth_dataset

RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"


class AblationConditionSummary(BaseModel):
    condition_id: str
    description: str
    total_scenarios: int
    tp: int
    fp: int
    fn: int
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    raw_alerts_emitted: int
    duplicate_emissions: int
    alert_noise_count: int
    raw_alert_delta_vs_full: int
    noise_delta_vs_full: int
    affected_scenarios: list[str] = Field(default_factory=list)


class AblationReport(BaseModel):
    dataset_version: str
    total_scenarios: int
    conditions: list[AblationConditionSummary] = Field(default_factory=list)


def _summarize_condition(
    condition_id: str,
    description: str,
    report: EventEvaluationReport,
    *,
    full_raw_alerts: Optional[int] = None,
    full_noise: Optional[int] = None,
) -> AblationConditionSummary:
    raw_alerts = sum(s.raw_predicted_alert_count for s in report.scenarios)
    noise = report.overall.fp
    affected = [s.eval_id for s in report.scenarios if s.fp > 0 or s.fn > 0]
    base_raw = full_raw_alerts if full_raw_alerts is not None else raw_alerts
    base_noise = full_noise if full_noise is not None else noise
    return AblationConditionSummary(
        condition_id=condition_id,
        description=description,
        total_scenarios=report.total_scenarios,
        tp=report.overall.tp,
        fp=report.overall.fp,
        fn=report.overall.fn,
        precision=report.overall.precision,
        recall=report.overall.recall,
        f1=report.overall.f1,
        raw_alerts_emitted=raw_alerts,
        duplicate_emissions=report.overall.duplicate_emissions_detected,
        alert_noise_count=noise,
        raw_alert_delta_vs_full=raw_alerts - base_raw,
        noise_delta_vs_full=noise - base_noise,
        affected_scenarios=affected,
    )


def run_ablation_suite(
    dataset: Optional[GroundTruthDataset] = None,
) -> AblationReport:
    """Compare full system vs disabled entity correlation, dedup, and zone eligibility policy."""
    ds = dataset or build_default_ground_truth_dataset()
    base_zm = ZoneManager.from_yaml(PROJECT_ROOT / "backend" / "config" / "zones.yaml")
    base_rules = RulesRegistry.from_yaml(PROJECT_ROOT / "backend" / "config" / "rules.yaml")

    # 1. Full system baseline
    rep_full = evaluate_ground_truth_dataset(ds, zone_manager=base_zm, rules=base_rules)
    full_sum = _summarize_condition(
        "full_system",
        "Full SKYTRACE pipeline (entity correlation + replay/cooldown dedup + zone policy enabled).",
        rep_full,
    )

    # 2. Entity correlation disabled
    rep_no_corr = evaluate_ground_truth_dataset(
        ds,
        zone_manager=base_zm,
        rules=base_rules,
        entity_tracker_factory=lambda repo: EntityTracker(repo, enable_correlation=False),
    )
    no_corr_sum = _summarize_condition(
        "no_entity_correlation",
        "EntityTracker candidate/visit linking disabled (isolated singleton entities per observation).",
        rep_no_corr,
        full_raw_alerts=full_sum.raw_alerts_emitted,
        full_noise=full_sum.alert_noise_count,
    )

    # 3. Replay & alert deduplication disabled
    no_dedup_rules = base_rules.model_copy(
        update={
            "RULE_RESTRICTED_ZONE_ENTRY": base_rules.RULE_RESTRICTED_ZONE_ENTRY.model_copy(
                update={"cooldown_sec": 0.0}
            ),
            "RULE_LOITERING": base_rules.RULE_LOITERING.model_copy(update={"cooldown_sec": 0.0}),
            "RULE_AFTER_HOURS_ACTIVITY": base_rules.RULE_AFTER_HOURS_ACTIVITY.model_copy(
                update={"cooldown_sec": 0.0}
            ),
            "RULE_REPEAT_ENTRY": base_rules.RULE_REPEAT_ENTRY.model_copy(
                update={"cooldown_sec": 0.0}
            ),
        }
    )
    rep_no_dedup = evaluate_ground_truth_dataset(
        ds,
        zone_manager=base_zm,
        rules=no_dedup_rules,
        entity_tracker_factory=lambda repo: EntityTracker(
            repo,
            isolate_same_scenario_replays=False,
            require_departure_for_intra_run_reentry=False,
        ),
        enable_alert_dedup=False,
    )
    no_dedup_sum = _summarize_condition(
        "no_replay_deduplication",
        "Alert cooldown/same-event suppression and intra-run departure/replay guards disabled.",
        rep_no_dedup,
        full_raw_alerts=full_sum.raw_alerts_emitted,
        full_noise=full_sum.alert_noise_count,
    )

    # 4. Zone eligibility policy disabled (public/entrance allowed for all monitored & repeat rules)
    permissive_zm = ZoneManager(
        [z.model_copy(update={"policy": ZonePolicy(repeat_entry=True)}) for z in base_zm.list_zones()]
    )
    permissive_rules = base_rules.model_copy(
        update={
            "RULE_LOITERING": base_rules.RULE_LOITERING.model_copy(
                update={"monitored_levels": ["public", "monitored", "restricted"]}
            ),
            "RULE_REPEAT_ENTRY": base_rules.RULE_REPEAT_ENTRY.model_copy(
                update={"monitored_levels": ["public", "monitored", "restricted"]}
            ),
        }
    )
    rep_no_zone = evaluate_ground_truth_dataset(
        ds,
        zone_manager=permissive_zm,
        rules=permissive_rules,
    )
    no_zone_sum = _summarize_condition(
        "no_zone_eligibility_policy",
        "Zone eligibility & public/entrance repeat-entry exclusions disabled (all zones monitored).",
        rep_no_zone,
        full_raw_alerts=full_sum.raw_alerts_emitted,
        full_noise=full_sum.alert_noise_count,
    )

    return AblationReport(
        dataset_version=ds.dataset_version,
        total_scenarios=len(ds.scenarios),
        conditions=[full_sum, no_corr_sum, no_dedup_sum, no_zone_sum],
    )


def save_ablation_results(
    report: AblationReport,
    output_dir: Path = RESULTS_DIR,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "ablation_results.json"
    csv_path = output_dir / "ablation_results.csv"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "condition_id",
                "total_scenarios",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
                "raw_alerts_emitted",
                "duplicate_emissions",
                "alert_noise_count",
                "raw_alert_delta_vs_full",
                "noise_delta_vs_full",
                "affected_scenarios",
            ],
        )
        writer.writeheader()
        for c in report.conditions:
            row = c.model_dump(exclude={"description"})
            row["affected_scenarios"] = ";".join(c.affected_scenarios)
            writer.writerow(row)
    return {"json": json_path, "csv": csv_path}


if __name__ == "__main__":
    rep = run_ablation_suite()
    paths = save_ablation_results(rep)
    for c in rep.conditions:
        print(
            f"{c.condition_id:28s} | TP={c.tp:2d} FP={c.fp:2d} FN={c.fn:2d} "
            f"P={c.precision} R={c.recall} F1={c.f1} "
            f"raw_alerts={c.raw_alerts_emitted:2d} (delta={c.raw_alert_delta_vs_full:+d}) "
            f"dups={c.duplicate_emissions} affected={c.affected_scenarios}"
        )
    print("Saved:", {k: str(v) for k, v in paths.items()})
