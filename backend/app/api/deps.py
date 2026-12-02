"""Shared service container and FastAPI dependency providers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from fastapi import Request

from backend.app.agents.analyst_agent import SecurityAnalystAgent
from backend.app.alerts.engine import RulesRegistry
from backend.app.config import PROJECT_ROOT, Settings, get_settings
from backend.app.event_engine.zone_manager import ZoneManager
from backend.app.memory.repository import EventMemoryRepository


@dataclass
class ServiceContainer:
    """Holds shared singleton services wired to one Settings & SQLite repository."""

    settings: Settings
    repo: EventMemoryRepository
    zone_manager: ZoneManager
    rules_registry: RulesRegistry
    analyst: SecurityAnalystAgent
    scenarios_dir: Path


def build_service_container(
    settings: Optional[Settings] = None,
    *,
    scenarios_dir: Optional[Path] = None,
) -> ServiceContainer:
    """Construct shared services cleanly for runtime or isolated test execution."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    repo = EventMemoryRepository(cfg.db_path)
    zone_manager = ZoneManager.from_yaml(cfg.zones_config_path)
    rules_registry = RulesRegistry.from_yaml(cfg.rules_config_path)
    analyst = SecurityAnalystAgent(repo, settings=cfg)
    scen_dir = scenarios_dir or (cfg.simulated_dir / "scenarios")
    return ServiceContainer(
        settings=cfg,
        repo=repo,
        zone_manager=zone_manager,
        rules_registry=rules_registry,
        analyst=analyst,
        scenarios_dir=scen_dir,
    )


def get_services(request: Request) -> ServiceContainer:
    """FastAPI dependency returning the app-scoped ServiceContainer."""
    return request.app.state.services  # type: ignore[no-any-return]
