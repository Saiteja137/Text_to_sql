"""Persistent run state, workflow events, and model call metrics."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..storage.conversations import append_turn
from .model_call import ModelCall

logger = logging.getLogger(__name__)


class TrackingAgent:
    """Persists workflow steps so the UI can report progress and errors."""

    def __init__(self, store_path: Path, run_id: str) -> None:
        self.store_path = store_path
        self.run_id = run_id

    def record_model_call(self, call: ModelCall) -> None:
        with closing(sqlite3.connect(self.store_path)) as connection, connection:
            if call.total_tokens is not None:
                connection.execute(
                    """UPDATE workflow_runs SET
                           prompt_tokens = COALESCE(prompt_tokens, 0) + ?,
                           completion_tokens = COALESCE(completion_tokens, 0) + ?,
                           total_tokens = COALESCE(total_tokens, 0) + ?
                       WHERE run_id = ?""",
                    (call.prompt_tokens or 0, call.completion_tokens or 0, call.total_tokens, self.run_id),
                )
            connection.execute(
                """INSERT INTO workflow_events (run_id, stage, status, detail, metadata_json, created_at)
                   VALUES (?, 'usage', 'completed', 'Model call metrics recorded.', ?, ?)""",
                (self.run_id, json.dumps(asdict(call)), time.time()),
            )

    def publish_answer_draft(self, draft: str | None) -> None:
        with closing(sqlite3.connect(self.store_path)) as connection, connection:
            connection.execute(
                "UPDATE workflow_runs SET answer_draft = ?, updated_at = ? WHERE run_id = ?",
                (draft, time.time(), self.run_id),
            )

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
                    answer = COALESCE(?, answer),
                    answer_draft = CASE WHEN ? THEN NULL ELSE answer_draft END,
                    context_json = COALESCE(?, context_json),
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
                    (metadata or {}).get("answer"),
                    terminal,
                    json.dumps(metadata["context"]) if "context" in (metadata or {}) else None,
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
                answer TEXT,
                answer_draft TEXT,
                context_json TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                total_tokens INTEGER,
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
            """
        )
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(workflow_runs)")
        }
        if "results_json" not in columns:
            connection.execute("ALTER TABLE workflow_runs ADD COLUMN results_json TEXT")
        if "answer" not in columns:
            connection.execute("ALTER TABLE workflow_runs ADD COLUMN answer TEXT")
        if "answer_draft" not in columns:
            connection.execute("ALTER TABLE workflow_runs ADD COLUMN answer_draft TEXT")
        if "context_json" not in columns:
            connection.execute("ALTER TABLE workflow_runs ADD COLUMN context_json TEXT")
        for column in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if column not in columns:
                connection.execute(f"ALTER TABLE workflow_runs ADD COLUMN {column} INTEGER")


def create_tracking_run(
    store_path: Path, run_id: str, *, conversation: tuple[str, str, str] | None = None,
    user_name: str | None = None,
) -> None:
    now = time.time()
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO workflow_runs (run_id, status, current_stage, created_at, updated_at,
                                       prompt_tokens, completion_tokens, total_tokens)
            VALUES (?, 'queued', 'queued', ?, ?, 0, 0, 0)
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
            append_turn(connection, session_id, workspace_id, run_id, question, user_name)


def get_tracking_run(store_path: Path, run_id: str) -> dict[str, Any] | None:
    with closing(sqlite3.connect(store_path)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN")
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
        "prompt_tokens": row["prompt_tokens"],
        "completion_tokens": row["completion_tokens"],
        "total_tokens": row["total_tokens"],
        "context": json.loads(row["context_json"]) if row["context_json"] else None,
        "sql": row["sql"],
        "results": json.loads(row["results_json"]) if row["results_json"] else None,
        "answer": row["answer"],
        "answer_draft": row["answer_draft"],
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
