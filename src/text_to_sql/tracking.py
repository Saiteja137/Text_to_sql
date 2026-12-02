from __future__ import annotations

import json
import hashlib
import logging
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from .conversations import append_turn

logger = logging.getLogger(__name__)


class TrackingAgent:
    """Persists workflow steps so the UI can report progress and errors."""

    def __init__(self, store_path: Path, run_id: str) -> None:
        self.store_path = store_path
        self.run_id = run_id

    def record(
        self,
        stage: str,
        status: str,
        detail: str,
        *,
        attempt: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = time.time()
        logger.info(
            "workflow run_id=%s stage=%s status=%s attempt=%s detail=%s",
            self.run_id,
            stage,
            status,
            attempt if attempt is not None else "-",
            detail,
        )
        with closing(sqlite3.connect(self.store_path)) as connection, connection:
            connection.execute(
                """
                INSERT INTO workflow_events
                    (run_id, stage, status, detail, attempt, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.run_id,
                    stage,
                    status,
                    detail[:2000],
                    attempt,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    now,
                ),
            )
            terminal = status == "failed" or (
                stage == "response" and status == "completed"
            )
            run_status = status if terminal else "running"
            connection.execute(
                """
                UPDATE workflow_runs
                SET status = ?, current_stage = ?, updated_at = ?,
                    attempts = COALESCE(?, attempts),
                    sql = COALESCE(?, sql),
                    results_json = COALESCE(?, results_json),
                    error = CASE WHEN ? = 'failed' THEN ? ELSE error END
                WHERE run_id = ?
                """,
                (
                    run_status,
                    stage,
                    now,
                    attempt,
                    (metadata or {}).get("sql"),
                    (
                        json.dumps(metadata["results"], ensure_ascii=False)
                        if "results" in (metadata or {})
                        else None
                    ),
                    status,
                    detail[:2000],
                    self.run_id,
                ),
            )


def initialize_tracking_store(store_path: Path) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS workflow_runs (
                run_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                current_stage TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                sql TEXT,
                results_json TEXT,
                error TEXT
            );
            CREATE TABLE IF NOT EXISTS workflow_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES workflow_runs(run_id),
                stage TEXT NOT NULL,
                status TEXT NOT NULL,
                detail TEXT NOT NULL,
                attempt INTEGER,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS workflow_events_run_id_event_id
                ON workflow_events(run_id, event_id);
            CREATE TABLE IF NOT EXISTS query_cache (
                cache_key TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                schema_hash TEXT NOT NULL,
                model TEXT NOT NULL,
                sql TEXT NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0,
                last_hit_at REAL
            );
            CREATE INDEX IF NOT EXISTS query_cache_expires_at
                ON query_cache(expires_at);
            """
        )
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(workflow_runs)")
        }
        if "results_json" not in columns:
            connection.execute("ALTER TABLE workflow_runs ADD COLUMN results_json TEXT")


def create_tracking_run(
    store_path: Path, run_id: str, *, conversation: tuple[str, str, str] | None = None
) -> None:
    now = time.time()
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO workflow_runs (run_id, status, current_stage, created_at, updated_at)
            VALUES (?, 'queued', 'queued', ?, ?)
            """,
            (run_id, now, now),
        )
        connection.execute(
            """
            INSERT INTO workflow_events (run_id, stage, status, detail, created_at)
            VALUES (?, 'queued', 'running', 'Request received; preparing workflow.', ?)
            """,
            (run_id, now),
        )
        if conversation is not None:
            session_id, workspace_id, question = conversation
            append_turn(connection, session_id, workspace_id, run_id, question)


def get_tracking_run(store_path: Path, run_id: str) -> dict[str, Any] | None:
    with closing(sqlite3.connect(store_path)) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            "SELECT * FROM workflow_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        events = connection.execute(
            """
            SELECT event_id, stage, status, detail, attempt, metadata_json, created_at
            FROM workflow_events WHERE run_id = ? ORDER BY event_id
            """,
            (run_id,),
        ).fetchall()
    return {
        "run_id": row["run_id"],
        "status": row["status"],
        "current_stage": row["current_stage"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "attempts": row["attempts"],
        "sql": row["sql"],
        "results": json.loads(row["results_json"]) if row["results_json"] else None,
        "error": row["error"],
        "events": [
            {
                "id": event["event_id"],
                "stage": event["stage"],
                "status": event["status"],
                "detail": event["detail"],
                "attempt": event["attempt"],
                "metadata": json.loads(event["metadata_json"]),
                "created_at": event["created_at"],
            }
            for event in events
        ],
    }


def _cache_key(question: str, schema: str, model: str) -> tuple[str, str]:
    normalized_question = " ".join(question.split()).casefold()
    schema_hash = hashlib.sha256(schema.encode("utf-8")).hexdigest()
    material = f"{normalized_question}\0{schema_hash}\0{model.strip().casefold()}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest(), schema_hash


def get_cached_sql(
    store_path: Path,
    question: str,
    schema: str,
    model: str,
    *,
    now: float | None = None,
) -> str | None:
    """Return a non-expired generated query and record the cache hit."""
    checked_at = time.time() if now is None else now
    key, _ = _cache_key(question, schema, model)
    with closing(sqlite3.connect(store_path)) as connection, connection:
        row = connection.execute(
            "SELECT sql FROM query_cache WHERE cache_key = ? AND expires_at > ?",
            (key, checked_at),
        ).fetchone()
        if row is None:
            connection.execute(
                "DELETE FROM query_cache WHERE cache_key = ? AND expires_at <= ?",
                (key, checked_at),
            )
            return None
        connection.execute(
            "UPDATE query_cache SET hit_count = hit_count + 1, last_hit_at = ? "
            "WHERE cache_key = ?",
            (checked_at, key),
        )
    return str(row[0])


def cache_sql(
    store_path: Path,
    question: str,
    schema: str,
    model: str,
    sql: str,
    ttl_seconds: int,
    *,
    now: float | None = None,
) -> None:
    """Persist a validated question-to-SQL mapping."""
    created_at = time.time() if now is None else now
    key, schema_hash = _cache_key(question, schema, model)
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO query_cache
                (cache_key, question, schema_hash, model, sql, created_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                sql = excluded.sql,
                created_at = excluded.created_at,
                expires_at = excluded.expires_at,
                hit_count = 0,
                last_hit_at = NULL
            """,
            (
                key,
                " ".join(question.split()),
                schema_hash,
                model.strip(),
                sql,
                created_at,
                created_at + ttl_seconds,
            ),
        )
