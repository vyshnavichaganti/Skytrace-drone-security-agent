"""Deterministic clean demo database seed script for SKYTRACE."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from backend.app.alerts.engine import AlertEngine, RulesRegistry
from backend.app.config import PROJECT_ROOT, Settings, get_settings
from backend.app.event_engine.correlator import TemporalEventCorrelator
from backend.app.event_engine.zone_manager import ZoneManager
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.text_perceiver import ingest_text_scenario, load_text_scenario
from backend.app.schemas import TelemetrySample

DEMO_SCENARIO_PLAN: tuple[tuple[str, str, bool], ...] = (
    ("01_normal_daytime_patrol.json", "demo_01_normal_daytime", True),
    ("02_vehicle_entering_leaving.json", "demo_02_vehicle_transit", True),
    ("03_vehicle_remaining_entrance.json", "demo_03_vehicle_short_stay", True),
    ("04_person_approaching_restricted.json", "demo_04_person_restricted", True),
    ("05_repeated_similar_vehicle.json", "demo_05_repeat_vehicle_a", True),
    ("05b_repeated_similar_vehicle_followup.json", "demo_05b_repeat_vehicle_b", True),
    ("06_nighttime_activity.json", "demo_06_nighttime_activity", True),
    ("07_unknown_object_observation.json", "demo_07_unknown_object", False),
    ("08_incomplete_frame_info.json", "demo_08_incomplete_frame", False),
    ("09_vehicle_loitering_entrance.json", "demo_09_vehicle_loitering", True),
)


class DemoSeedSummary(BaseModel):
    """Summary returned after seeding a SKYTRACE demo SQLite database."""

    db_path: str
    reset_performed: bool
    runs_seeded: list[str] = Field(default_factory=list)
    runs_skipped_existing: list[str] = Field(default_factory=list)
    total_patrols: int
    total_frames: int
    total_observations: int
    total_events: int
    total_alerts: int
    total_suppressed_alerts: int


def _remove_sqlite_bundle(db_path: Path) -> bool:
    removed = False
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists() and candidate.is_file():
            candidate.unlink()
            removed = True
    return removed


def _demo_telemetry(run_id: str, frames: list) -> list[TelemetrySample]:
    return [
        TelemetrySample(
            run_id=run_id,
            timestamp_sec=float(fr.timestamp_sec),
            lat=12.9716 + 0.0001 * i,
            lon=77.5946 + 0.0001 * i,
            alt_m=30.0,
            heading_deg=90.0,
            speed_mps=1.5,
            camera_zone_hint=fr.zone_id,
            data_origin="simulated_telemetry",
        )
        for i, fr in enumerate(frames)
    ]


def seed_demo_database(
    db_path: Optional[Path] = None,
    *,
    reset: bool = False,
    allow_reset_primary: bool = False,
    scenarios_dir: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> DemoSeedSummary:
    """Populate a deterministic demo SQLite database reproducibly.

    Repeated execution behavior:
    - With ``reset=False`` (default), existing ``demo_*`` patrol ``run_id`` rows are preserved and
      skipped idempotently, preventing duplicate events, alerts, or entity appearances.
    - With ``reset=True``, only the target database file (plus its WAL/SHM sidecars) is removed and
      re-created cleanly. Resetting the primary ``settings.db_path`` requires ``allow_reset_primary=True``.
    """
    cfg = settings or get_settings()
    target_db = Path(db_path) if db_path is not None else cfg.demo_db_path
    if not target_db.is_absolute():
        target_db = (PROJECT_ROOT / target_db).resolve()

    reset_performed = False
    if reset:
        if target_db.resolve() == cfg.db_path.resolve() and not allow_reset_primary:
            raise ValueError(
                f"Refusing to reset primary database '{target_db}' without allow_reset_primary=True."
            )
        reset_performed = _remove_sqlite_bundle(target_db)

    target_db.parent.mkdir(parents=True, exist_ok=True)
    repo = EventMemoryRepository(target_db)
    zone_manager = ZoneManager.from_yaml(cfg.zones_config_path)
    rules_registry = RulesRegistry.from_yaml(cfg.rules_config_path)
    alert_engine = AlertEngine(repo, rules=rules_registry)
    correlator = TemporalEventCorrelator(
        repo,
        zone_manager=zone_manager,
        alert_engine=alert_engine,
    )
    scen_root = scenarios_dir or (cfg.simulated_dir / "scenarios")

    seeded: list[str] = []
    skipped: list[str] = []

    for filename, run_id, with_telemetry in DEMO_SCENARIO_PLAN:
        if repo.get_patrol_run(run_id) is not None:
            skipped.append(run_id)
            continue

        scenario = load_text_scenario(scen_root / filename)
        tel = _demo_telemetry(run_id, scenario.frames) if with_telemetry else None
        ingest_res = ingest_text_scenario(
            repo,
            scenario,
            run_id=run_id,
            telemetry_samples=tel,
        )
        correlator.process_observations(ingest_res.observations)
        repo.update_patrol_run(run_id, "completed")
        seeded.append(run_id)

    counts = repo.get_dashboard_counts()
    return DemoSeedSummary(
        db_path=str(target_db),
        reset_performed=reset_performed,
        runs_seeded=seeded,
        runs_skipped_existing=skipped,
        total_patrols=counts["total_patrols"],
        total_frames=counts["total_frames"],
        total_observations=counts["total_observations"],
        total_events=counts["total_events"],
        total_alerts=counts["total_alerts"],
        total_suppressed_alerts=counts["total_suppressed_alerts"],
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Seed clean SKYTRACE demo SQLite database")
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Target SQLite path (defaults to SKYTRACE_DEMO_DB_PATH / data/demo_skytrace.db).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and rebuild the target demo database before seeding.",
    )
    args = parser.parse_args(argv)

    summary = seed_demo_database(args.db, reset=args.reset)
    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
