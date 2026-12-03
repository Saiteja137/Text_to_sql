"""Service health, database schema, public settings, and Swagger."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse

from ..auth.identity import Authenticated, sql_policy_for_identity
from ..config.settings import Settings
from ..config.sql_policy import COLLEGE_SQL_POLICY
from ..storage.database import get_database_freshness, get_schema
from ..storage.document_index import DocumentIndex


def system_router(settings: Settings) -> APIRouter:
    router = APIRouter(tags=["System"])
    sql_policy = settings.get("SQL_ACCESS_POLICY", COLLEGE_SQL_POLICY)

    @router.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        try:
            get_schema(Path(settings["DATABASE_PATH"]), policy=sql_policy)
            with sqlite3.connect(Path(settings["STATE_DB_PATH"]), timeout=2.0) as conn:
                conn.execute("SELECT 1").fetchone()
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            raise HTTPException(status_code=503, detail=f"Database is unavailable: {exc}") from exc
        active_runs = len(getattr(request.app.state, "run_tasks", ()))
        return {"status": "ok", "active_runs": active_runs}

    @router.get("/api/schema")
    async def schema(identity: Authenticated) -> dict[str, str]:
        policy = sql_policy_for_identity(sql_policy, identity)
        try:
            return {"schema": get_schema(Path(settings["DATABASE_PATH"]), policy=policy)}
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            raise HTTPException(status_code=503, detail=f"Database is unavailable: {exc}") from exc

    @router.get("/api/config")
    async def public_config() -> dict[str, Any]:
        return {
            "cache_enabled": settings["QUERY_CACHE_TTL_SECONDS"] > 0,
            "chat_context_max_tokens": settings["CHAT_CONTEXT_MAX_TOKENS"],
            "cache_ttl_seconds": settings["QUERY_CACHE_TTL_SECONDS"],
        }

    @router.get("/api/freshness")
    async def freshness(identity: Authenticated) -> dict[str, Any]:
        doc_path = Path(settings["DOCUMENT_INDEX_PATH"])
        source_id = settings.get("DOCUMENT_SYNC_SOURCE_ID", "company")
        doc_status = DocumentIndex(doc_path).get_sync_status(source_id) if doc_path.is_file() else None
        try:
            db_freshness = get_database_freshness(Path(settings["DATABASE_PATH"]))
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            raise HTTPException(status_code=503, detail=f"Database is unavailable: {exc}") from exc
        return {"database": db_freshness, "documents": doc_status}

    @router.get("/", include_in_schema=False)
    async def swagger_index() -> RedirectResponse:
        return RedirectResponse("docs")

    return router
