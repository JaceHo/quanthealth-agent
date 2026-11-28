"""Agent-only FastAPI entry (no payments / product routes)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.agent_routes import router as agent_router
from app.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="0.3.0")
    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(agent_router)

    demo = Path(__file__).resolve().parents[2] / "frontend" / "agent-demo"
    if demo.is_dir():
        app.mount("/agent-demo", StaticFiles(directory=str(demo), html=True), name="agent-demo")
    return app


app = create_app()
