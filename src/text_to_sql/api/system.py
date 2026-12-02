"""Service health, database schema, public settings, and Swagger."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import RedirectResponse

from ..config.settings import Settings
from ..storage.database import get_schema


def system_router(settings: Settings) -> APIRouter:
    router = APIRouter(tags=["System"])

    @router.get("/api/health")
    async def health() -> dict[str, str]:
        try:
            get_schema(Path(settings["DATABASE_PATH"]))
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            raise HTTPException(status_code=503, detail=f"Database is unavailable: {exc}") from exc
        return {"status": "ok"}

    @router.get("/api/schema")
    async def schema() -> dict[str, str]:
        try:
            return {"schema": get_schema(Path(settings["DATABASE_PATH"]))}
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            raise HTTPException(status_code=503, detail=f"Database is unavailable: {exc}") from exc

    @router.get("/api/config")
    async def public_config() -> dict[str, Any]:
        return {
            "cache_enabled": settings["QUERY_CACHE_TTL_SECONDS"] > 0,
            "chat_context_max_tokens": settings["CHAT_CONTEXT_MAX_TOKENS"],
            "cache_ttl_seconds": settings["QUERY_CACHE_TTL_SECONDS"],
        }

    @router.get("/", include_in_schema=False)
    async def swagger_index() -> RedirectResponse:
        return RedirectResponse("docs")

    return router
