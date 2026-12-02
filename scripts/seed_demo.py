"""Seed a clean, idempotent data/demo.db using the canonical API scenario execution path."""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings
from backend.app.main import create_app
from backend.app.memory.repository import EventMemoryRepository
from backend.app.perception.text_perceiver import load_text_scenario

CANONICAL_SCENARIOS: tuple[str, ...] = (
    "01_night_loiter.yaml",
    "02_f150_repeat_entry.yaml",
    "03_normal_day.yaml",
)


def _remove_sqlite_bundle(db_path: Path) -> bool:
    removed = False
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists() and candidate.is_file():
            candidate.unlink()
            removed = True
    return removed


def _resolve_target_db(db_path: Optional[Path]) -> Path:
    default_primary = (PROJECT_ROOT / "data" / "skytrace.db").resolve()

    if db_path is not None:
        raw_target = Path(db_path)
    else:
        env_db = os.environ.get("SKYTRACE_DB_PATH", "").strip()
        raw_target = Path(env_db) if env_db else (PROJECT_ROOT / "data" / "demo.db")

    target_db = raw_target if raw_target.is_absolute() else (PROJECT_ROOT / raw_target)
    target_db = target_db.resolve()

    if target_db == default_primary:
        raise ValueError(
            f"Refusing to modify primary database '{target_db}'. Use a separate demo DB path."
        )
    return target_db


def seed_canonical_demo(
    db_path: Optional[Path] = None,
    *,
    reset: bool = False,
) -> dict[str, object]:
    """Seed data/demo.db idempotently via the FastAPI scenario execution route."""
    base_settings = get_settings()
    target_db = _resolve_target_db(db_path)
    scenarios_dir = PROJECT_ROOT / "data" / "simulated" / "scenarios"

    if reset:
        _remove_sqlite_bundle(target_db)
    target_db.parent.mkdir(parents=True, exist_ok=True)

    cfg = base_settings.model_copy(update={"db_path": target_db})
    seeded_scenarios: list[str] = []
    skipped_scenarios: list[str] = []

    with TestClient(create_app(cfg, scenarios_dir=scenarios_dir)) as client:
        repo = EventMemoryRepository(target_db)
        for scenario_file in CANONICAL_SCENARIOS:
            scen = load_text_scenario(scenarios_dir / scenario_file)
            existing = repo.find_canonical_patrol_for_scenario(scen.scenario_id)
            if existing is not None:
                skipped_scenarios.append(scenario_file)
                continue
            resp = client.post(f"/api/scenarios/{scenario_file}/run", json={})
            resp.raise_for_status()
            seeded_scenarios.append(scenario_file)

        summary_resp = client.get("/api/dashboard/summary")
        summary_resp.raise_for_status()
        summary = summary_resp.json()

        patrols_resp = client.get("/api/patrols")
        patrols_resp.raise_for_status()
        patrols = patrols_resp.json()

        alerts: list[dict[str, object]] = []
        telemetry_counts: Counter[str] = Counter()
        telemetry_by_patrol: dict[str, dict[str, int]] = {}
        event_cache: dict[str, dict[str, object]] = {}

        for patrol in patrols:
            run_id = str(patrol["run_id"])
            frames_resp = client.get(f"/api/patrols/{run_id}/frames")
            frames_resp.raise_for_status()
            patrol_tel: Counter[str] = Counter()
            for fr in frames_resp.json():
                q = str(fr["frame"]["telemetry_quality"])
                telemetry_counts[q] += 1
                patrol_tel[q] += 1
            telemetry_by_patrol[run_id] = dict(patrol_tel)

            ev_resp = client.get(f"/api/patrols/{run_id}/events")
            ev_resp.raise_for_status()
            for ev in ev_resp.json():
                event_cache[str(ev["event_id"])] = ev

            al_resp = client.get(f"/api/patrols/{run_id}/alerts")
            al_resp.raise_for_status()
            for al in al_resp.json():
                ev = event_cache.get(str(al["event_id"]), {})
                dna_temporal = ev.get("dna", {}).get("temporal", {}) if isinstance(ev, dict) else {}
                al["event_start_utc"] = dna_temporal.get("start_utc")
                al["event_end_utc"] = dna_temporal.get("end_utc")
                al["trigger_timestamp_sec"] = al.get("rule_trace", {}).get("trigger_timestamp_sec")
                alerts.append(al)

        entity_histories: list[dict[str, object]] = []
        for ent in repo.list_entities(limit=500):
            eh_resp = client.get(f"/api/entities/{ent.entity_id}/history")
            eh_resp.raise_for_status()
            eh = eh_resp.json()
            entity_histories.append(
                {
                    "entity_id": ent.entity_id,
                    "object_label": ent.object_label,
                    "identity_status": ent.identity_status,
                    "visit_count": ent.visit_count,
                    "patrol_ids": list(ent.patrol_ids),
                    "appearances_count": len(eh["appearances"]),
                    "is_identity_verified": eh["is_identity_verified"],
                }
            )

    print(f"Demo DB:      {target_db}")
    print(f"Seeded:       {seeded_scenarios or 'none (already seeded)'}")
    if skipped_scenarios:
        print(f"Skipped:      {skipped_scenarios}")
    print(f"Patrols:      {summary['total_patrols']}")
    print(f"Frames:       {summary['total_frames']}")
    print(f"Observations: {summary['total_observations']}")
    print(f"Events:       {summary['total_events']}")
    print(f"Alerts:       {summary['total_alerts']}")
    print(f"Telemetry Quality: {dict(telemetry_counts)}")
    for patrol in patrols:
        rid = str(patrol["run_id"])
        print(
            f"  - Patrol {rid} | telemetry_origin={patrol['telemetry_origin']} | "
            f"telemetry_quality={telemetry_by_patrol.get(rid, {})}"
        )
    if alerts:
        print("Alerts:")
        for al in alerts:
            ts_window = (
                f"{al['event_start_utc']}..{al['event_end_utc']}"
                if al.get("event_start_utc")
                else f"t={al.get('trigger_timestamp_sec')}s"
            )
            print(
                f"  - {al['alert_id']} | rule_id={al['rule_id']} | severity={al['severity']} | "
                f"created_at={al['created_at']} | event_window={ts_window} | "
                f"trigger_ts_sec={al.get('trigger_timestamp_sec')} | run_id={al['run_id']}"
            )
    else:
        print("Alerts: none")

    if entity_histories:
        print("Entity Candidate History:")
        for eh in entity_histories:
            print(
                f"  - {eh['entity_id']} ({eh['object_label']}) | status={eh['identity_status']} | "
                f"visits={eh['visit_count']} | appearances={eh['appearances_count']} | "
                f"patrols={eh['patrol_ids']} | verified={eh['is_identity_verified']}"
            )
    else:
        print("Entity Candidate History: none")

    return {
        "db_path": str(target_db),
        "seeded": seeded_scenarios,
        "skipped": skipped_scenarios,
        "total_patrols": summary["total_patrols"],
        "total_frames": summary["total_frames"],
        "total_observations": summary["total_observations"],
        "total_events": summary["total_events"],
        "total_alerts": summary["total_alerts"],
        "telemetry_quality_counts": dict(telemetry_counts),
        "telemetry_by_patrol": telemetry_by_patrol,
        "entity_histories": entity_histories,
        "alerts": alerts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed fresh or idempotent data/demo.db via the SKYTRACE API scenario pipeline."
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Target demo SQLite path (defaults to SKYTRACE_DB_PATH or data/demo.db; never modifies data/skytrace.db).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Remove existing demo DB before seeding fresh canonical scenarios.",
    )
    args = parser.parse_args()
    seed_canonical_demo(args.db_path, reset=args.reset)


if __name__ == "__main__":
    main()
