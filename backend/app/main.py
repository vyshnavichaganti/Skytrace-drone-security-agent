"""FastAPI application entrypoint for SKYTRACE."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.deps import ServiceContainer, build_service_container
from backend.app.api.routes import router
from backend.app.config import Settings, get_settings


def create_app(
    settings: Optional[Settings] = None,
    *,
    scenarios_dir: Optional[Path] = None,
) -> FastAPI:
    """Create and configure the SKYTRACE FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        services: ServiceContainer = build_service_container(
            cfg,
            scenarios_dir=scenarios_dir,
        )
        application.state.services = services
        yield

    application = FastAPI(
        title="SKYTRACE — Drone Security Analyst API",
        version="0.8.0",
        description="Evidence-first drone security analysis, Event DNA, deterministic alerts, and LangGraph analyst API.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(router)
    return application


app = create_app()
