"""Pytest fixtures for SKYTRACE backend tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure project root is importable regardless of pytest invocation working directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.memory.repository import EventMemoryRepository  # noqa: E402


@pytest.fixture()
def temp_db_path(tmp_path: Path) -> Path:
    """Provide an isolated temporary SQLite database path per test."""
    return tmp_path / "test_skytrace.db"


@pytest.fixture()
def repo(temp_db_path: Path) -> EventMemoryRepository:
    """Provide an initialized EventMemoryRepository backed by a temp SQLite DB."""
    return EventMemoryRepository(temp_db_path)
