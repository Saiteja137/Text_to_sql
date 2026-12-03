"""Persistent run state, workflow events, and model call metrics."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..agents.execution_budget import agent_deadline, remaining_seconds
from ..storage.conversations import append_turn
from ..storage.pool import enable_wal_mode
from .cost import estimate_model_cost_usd
from .logging import redact_sensitive_data, redact_sensitive_text
from .metrics import metrics
from .model_call import ModelCall

logger = logging.getLogger(__name__)


def discard_progress(*args: object, **kwargs: object) -> None:
    """Allow a standalone agent to run without a persisted chat trace."""


class TrackingAgent:
    """Persists workflow steps so the UI can report progress and errors."""

    def __init__(self, store_path: Path, run_id: str) -> None:
        self.store_path = store_path
        self.run_id = run_id

    def record_model_call(self, call: ModelCall) -> None:
        if remaining_seconds() == 0:
            return
        cost_usd = call.estimated_cost_usd or estimate_model_cost_usd(
            call.model, call.prompt_tokens, call.completion_tokens, call.cached_tokens,
        )
        model_label = call.model or "default"
        metrics.observe(
            "llm_call_duration_seconds",
            call.elapsed_seconds,
            help_text="Latency of individual LLM API calls.",
            operation=call.operation,
            model=model_label,
        )
        if call.prompt_tokens:
            metrics.inc("llm_tokens_total", call.prompt_tokens, help_text="Total LLM tokens consumed.", token_type="prompt", model=model_label)
        if call.completion_tokens:
            metrics.inc("llm_tokens_total", call.completion_tokens, help_text="Total LLM tokens consumed.", token_type="completion", model=model_label)
        if call.cached_tokens:
            metrics.inc("llm_tokens_total", call.cached_tokens, help_text="Total LLM tokens consumed.", token_type="cached", model=model_label)
        if call.total_tokens:
            metrics.inc("llm_tokens_total", call.total_tokens, help_text="Total LLM tokens consumed.", token_type="total", model=model_label)
        if cost_usd > 0:
            metrics.inc("llm_cost_usd_total", cost_usd, help_text="Estimated cumulative LLM cost in USD.", model=model_label)
        payload = asdict(call)
        payload["estimated_cost_usd"] = cost_usd
        with closing(sqlite3.connect(self.store_path, timeout=15.0)) as connection, connection:
            if call.total_tokens is not None or cost_usd > 0:
                connection.execute(
                    """UPDATE workflow_runs SET
                           prompt_tokens = COALESCE(prompt_tokens, 0) + ?,
                           completion_tokens = COALESCE(completion_tokens, 0) + ?,
                           total_tokens = COALESCE(total_tokens, 0) + ?,
                           estimated_cost_usd = COALESCE(estimated_cost_usd, 0.0) + ?
                       WHERE run_id = ? AND status NOT IN ('failed', 'completed')""",
                    (call.prompt_tokens or 0, call.completion_tokens or 0, call.total_tokens or 0, cost_usd, self.run_id),
                )
            connection.execute(
                """INSERT INTO workflow_events (run_id, stage, status, detail, metadata_json, created_at)
                   SELECT run_id, 'usage', 'completed', 'Model call metrics recorded.', ?, ?
                   FROM workflow_runs WHERE run_id = ? AND status NOT IN ('failed', 'completed')""",
                (json.dumps(payload), time.time(), self.run_id),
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
        if remaining_seconds() == 0:
            return
        if agent_deadline.get() is not None and status == "failed":
            status = "branch_failed"
        now = time.time()
        safe_detail = redact_sensitive_text(detail[:2000])
        safe_metadata = redact_sensitive_data(metadata or {})
        logger.info(
            "workflow run_id=%s stage=%s status=%s attempt=%s detail=%s",
            self.run_id,
            stage,
            status,
            attempt if attempt is not None else "-",
            safe_detail,
        )
        with closing(sqlite3.connect(self.store_path, timeout=15.0)) as connection, connection:
            connection.execute(
                """
                INSERT INTO workflow_events
                    (run_id, stage, status, detail, attempt, metadata_json, created_at)
                SELECT run_id, ?, ?, ?, ?, ?, ?
                FROM workflow_runs WHERE run_id = ? AND status NOT IN ('failed', 'completed')
                """,
                (
                    stage,
                    status,
                    safe_detail,
                    attempt,
                    json.dumps(safe_metadata, ensure_ascii=False),
                    now,
                    self.run_id,
                ),
            )
            terminal = status == "failed" or (
                stage == "response" and status == "completed"
            )
            run_status = "awaiting_approval" if status == "awaiting_approval" else (status if terminal else "running")
            if terminal:
                created_row = connection.execute(
                    "SELECT created_at, status FROM workflow_runs WHERE run_id = ?", (self.run_id,),
                ).fetchone()
                if created_row is not None and created_row[1] not in ("failed", "completed"):
                    metrics.inc("workflow_runs_total", help_text="Completed and failed workflow runs.", status=run_status)
                    metrics.observe(
                        "query_run_duration_seconds",
                        max(0.0, now - float(created_row[0])),
                        help_text="End-to-end duration of query workflow runs.",
                        status=run_status,
                    )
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
                    document_refs_json = COALESCE(?, document_refs_json),
                    error = CASE WHEN ? = 'failed' THEN ? ELSE error END
                WHERE run_id = ? AND status NOT IN ('failed', 'completed')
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
                    json.dumps(metadata["document_refs"]) if "document_refs" in (metadata or {}) else None,
                    status,
                    safe_detail,
                    self.run_id,
                ),
            )


def initialize_tracking_store(store_path: Path) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    enable_wal_mode(store_path)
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
                error TEXT,
                owner_scope TEXT,
                document_refs_json TEXT NOT NULL DEFAULT '[]',
                question TEXT,
                correlation_id TEXT,
                estimated_cost_usd REAL NOT NULL DEFAULT 0.0
            );
            CREATE TABLE IF NOT EXISTS trace_spans (
                span_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES workflow_runs(run_id),
                correlation_id TEXT,
                span_name TEXT NOT NULL,
                stage TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at REAL NOT NULL,
                ended_at REAL NOT NULL,
                duration_ms REAL NOT NULL,
                attributes_json TEXT NOT NULL DEFAULT '{}',
                error TEXT
            );
            CREATE INDEX IF NOT EXISTS trace_spans_run_id ON trace_spans(run_id, started_at);
            CREATE TABLE IF NOT EXISTS run_feedback (
                feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL UNIQUE REFERENCES workflow_runs(run_id),
                owner_scope TEXT NOT NULL,
                actor TEXT NOT NULL,
                rating TEXT NOT NULL,
                comment TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS query_idempotency (
                owner_scope TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                run_id TEXT NOT NULL REFERENCES workflow_runs(run_id),
                created_at REAL NOT NULL,
                PRIMARY KEY (owner_scope, idempotency_key)
            );
            CREATE TABLE IF NOT EXISTS human_escalations (
                escalation_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL UNIQUE REFERENCES workflow_runs(run_id),
                owner_scope TEXT NOT NULL,
                category TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL,
                agent_statuses_json TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                decision_by TEXT,
                decision_note TEXT,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                decided_at REAL
            );
            CREATE TABLE IF NOT EXISTS human_audit_log (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES workflow_runs(run_id),
                owner_scope TEXT NOT NULL,
                action TEXT NOT NULL,
                actor TEXT NOT NULL,
                detail TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS human_audit_run ON human_audit_log(run_id, audit_id);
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
        if "owner_scope" not in columns:
            connection.execute("ALTER TABLE workflow_runs ADD COLUMN owner_scope TEXT")
        if "document_refs_json" not in columns:
            connection.execute("ALTER TABLE workflow_runs ADD COLUMN document_refs_json TEXT NOT NULL DEFAULT '[]'")
        if "question" not in columns:
            connection.execute("ALTER TABLE workflow_runs ADD COLUMN question TEXT")
        if "correlation_id" not in columns:
            connection.execute("ALTER TABLE workflow_runs ADD COLUMN correlation_id TEXT")
        if "estimated_cost_usd" not in columns:
            connection.execute("ALTER TABLE workflow_runs ADD COLUMN estimated_cost_usd REAL NOT NULL DEFAULT 0.0")


def create_tracking_run(
    store_path: Path, run_id: str, *, conversation: tuple[str, str, str] | None = None,
    owner_scope: str | None = None, question: str | None = None,
    correlation_id: str | None = None,
) -> None:
    if conversation is not None:
        if owner_scope is None:
            owner_scope = conversation[1]
        elif conversation[1] != owner_scope and not conversation[1].startswith(f"{owner_scope}:"):
            raise LookupError("Conversation not found.")
        question = question or conversation[2]
    now = time.time()
    with closing(sqlite3.connect(store_path, timeout=15.0)) as connection, connection:
        connection.execute(
            """
            INSERT INTO workflow_runs (run_id, owner_scope, status, current_stage, created_at, updated_at,
                                       prompt_tokens, completion_tokens, total_tokens, question, correlation_id,
                                       estimated_cost_usd)
            VALUES (?, ?, 'queued', 'queued', ?, ?, 0, 0, 0, ?, ?, 0.0)
            """,
            (run_id, owner_scope, now, now, question, correlation_id),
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


def _format_tracking_run(row: Any, events: list[Any], escalation: Any) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "correlation_id": row["correlation_id"],
        "status": row["status"],
        "current_stage": row["current_stage"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "attempts": row["attempts"],
        "prompt_tokens": row["prompt_tokens"],
        "completion_tokens": row["completion_tokens"],
        "total_tokens": row["total_tokens"],
        "estimated_cost_usd": row["estimated_cost_usd"],
        "context": json.loads(row["context_json"]) if row["context_json"] else None,
        "sql": row["sql"],
        "results": json.loads(row["results_json"]) if row["results_json"] else None,
        "answer": row["answer"],
        "answer_draft": row["answer_draft"],
        "error": row["error"],
        "escalation": {
            "escalation_id": escalation["escalation_id"],
            "category": escalation["category"],
            "reason": escalation["reason"],
            "status": escalation["status"],
            "agent_statuses": json.loads(escalation["agent_statuses_json"]),
            "decision_by": escalation["decision_by"],
            "decision_note": escalation["decision_note"],
            "created_at": escalation["created_at"],
            "expires_at": escalation["expires_at"],
            "decided_at": escalation["decided_at"],
        } if escalation is not None else None,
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


def get_tracking_run(
    store_path: Path, run_id: str, *, owner_scope: str | None = None,
    documents_allowed: Callable[[str], bool] | None = None,
) -> dict[str, Any] | None:
    with closing(sqlite3.connect(store_path)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN")
        if owner_scope is None:
            row = connection.execute("SELECT * FROM workflow_runs WHERE run_id = ?", (run_id,)).fetchone()
        else:
            row = connection.execute(
                "SELECT * FROM workflow_runs WHERE run_id = ? AND owner_scope = ?", (run_id, owner_scope),
            ).fetchone()
        if row is None or (documents_allowed is not None and not documents_allowed(row["document_refs_json"])):
            return None
        events = connection.execute(
            """
            SELECT event_id, stage, status, detail, attempt, metadata_json, created_at
            FROM workflow_events WHERE run_id = ? ORDER BY event_id
            """,
            (run_id,),
        ).fetchall()
        escalation = connection.execute(
            "SELECT * FROM human_escalations WHERE run_id = ?", (run_id,),
        ).fetchone()
    return _format_tracking_run(row, events, escalation)


def lookup_idempotent_run(
    store_path: Path, owner_scope: str, idempotency_key: str, request_hash: str,
) -> tuple[str, str] | None:
    with closing(sqlite3.connect(store_path)) as connection:
        row = connection.execute(
            """SELECT i.request_hash, r.run_id, r.status
               FROM query_idempotency i JOIN workflow_runs r USING (run_id)
               WHERE i.owner_scope = ? AND i.idempotency_key = ?""",
            (owner_scope, idempotency_key),
        ).fetchone()
    if row is None:
        return None
    if row[0] != request_hash:
        raise ValueError("Idempotency-Key was already used for a different request.")
    return str(row[1]), str(row[2])


def register_idempotent_run(
    store_path: Path, owner_scope: str, idempotency_key: str, request_hash: str, run_id: str,
) -> None:
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute(
            """INSERT OR IGNORE INTO query_idempotency (owner_scope, idempotency_key, request_hash, run_id, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (owner_scope, idempotency_key, request_hash, run_id, time.time()),
        )


def recover_interrupted_runs(store_path: Path) -> int:
    """Mark orphaned queued/running workflows from a prior process as failed/recoverable."""
    now = time.time()
    message = "The workflow was interrupted by a server restart and can be retried."
    with closing(sqlite3.connect(store_path)) as connection, connection:
        rows = connection.execute(
            "SELECT run_id FROM workflow_runs WHERE status IN ('queued', 'running')"
        ).fetchall()
        if not rows:
            return 0
        connection.executemany(
            """INSERT INTO workflow_events (run_id, stage, status, detail, created_at)
               VALUES (?, 'recovery', 'failed', ?, ?)""",
            [(run_id, message, now) for (run_id,) in rows],
        )
        connection.execute(
            """UPDATE workflow_runs
               SET status = 'failed', current_stage = 'recovery', error = ?, updated_at = ?
               WHERE status IN ('queued', 'running')""",
            (message, now),
        )
        return len(rows)


def requeue_failed_run(
    store_path: Path, run_id: str, *, owner_scope: str,
) -> tuple[str, str | None, str | None] | None:
    """Safely reset a failed run to queued for idempotent retry without duplicating chat_turns."""
    now = time.time()
    with closing(sqlite3.connect(store_path)) as connection, connection:
        row = connection.execute(
            """SELECT r.status, r.question, t.session_id, s.workspace_id
               FROM workflow_runs r
               LEFT JOIN chat_turns t USING (run_id)
               LEFT JOIN chat_sessions s USING (session_id)
               WHERE r.run_id = ? AND r.owner_scope = ?""",
            (run_id, owner_scope),
        ).fetchone()
        if row is None or row[0] != "failed" or not row[1]:
            return None
        updated = connection.execute(
            """UPDATE workflow_runs
               SET status = 'queued', current_stage = 'queued', error = NULL, updated_at = ?
               WHERE run_id = ? AND owner_scope = ? AND status = 'failed'""",
            (now, run_id, owner_scope),
        )
        if not updated.rowcount:
            return None
        connection.execute(
            """INSERT INTO workflow_events (run_id, stage, status, detail, created_at)
               VALUES (?, 'recovery', 'running', 'Retrying interrupted or failed workflow.', ?)""",
            (run_id, now),
        )
        workspace = row[3]
        if isinstance(workspace, str) and workspace.startswith(f"{owner_scope}:"):
            workspace = workspace[len(owner_scope) + 1:]
        return str(row[1]), (str(row[2]) if row[2] else None), workspace


def create_escalation(
    store_path: Path,
    *,
    run_id: str,
    owner_scope: str,
    category: str,
    reason: str,
    agent_statuses: dict[str, str],
    evidence: dict[str, Any],
    timeout_seconds: int,
    actor: str = "system",
    now: float | None = None,
) -> str:
    import uuid

    ts = time.time() if now is None else now
    escalation_id = uuid.uuid4().hex
    expires_at = ts + timeout_seconds
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute(
            """INSERT INTO human_escalations (
                   escalation_id, run_id, owner_scope, category, reason, status,
                   agent_statuses_json, evidence_json, created_at, expires_at
               ) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)
               ON CONFLICT(run_id) DO UPDATE SET
                   category = excluded.category, reason = excluded.reason, status = 'pending',
                   agent_statuses_json = excluded.agent_statuses_json, evidence_json = excluded.evidence_json,
                   created_at = excluded.created_at, expires_at = excluded.expires_at,
                   decision_by = NULL, decision_note = NULL, decided_at = NULL""",
            (
                escalation_id, run_id, owner_scope, category, reason[:500],
                json.dumps(agent_statuses), json.dumps(evidence, ensure_ascii=False),
                ts, expires_at,
            ),
        )
        connection.execute(
            """INSERT INTO human_audit_log (run_id, owner_scope, action, actor, detail, created_at)
               VALUES (?, ?, 'escalated', ?, ?, ?)""",
            (run_id, owner_scope, actor, f"[{category}] {reason[:500]}", ts),
        )
        connection.execute(
            """INSERT INTO workflow_events (run_id, stage, status, detail, metadata_json, created_at)
               VALUES (?, 'escalation', 'awaiting_approval', ?, ?, ?)""",
            (run_id, reason[:500], json.dumps({"escalation_id": escalation_id, "category": category}), ts),
        )
        connection.execute(
            """UPDATE workflow_runs
               SET status = 'awaiting_approval', current_stage = 'escalation', updated_at = ?
               WHERE run_id = ?""",
            (ts, run_id),
        )
    metrics.inc("human_escalations_total", help_text="Human escalation lifecycle events.", category=category, event="created")
    return escalation_id


def resolve_escalation(
    store_path: Path,
    run_id: str,
    *,
    owner_scope: str,
    decision: str,
    actor: str,
    note: str | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    ts = time.time() if now is None else now
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            """SELECT e.*, r.question, t.session_id, s.workspace_id
               FROM human_escalations e
               JOIN workflow_runs r USING (run_id)
               LEFT JOIN chat_turns t USING (run_id)
               LEFT JOIN chat_sessions s USING (session_id)
               WHERE e.run_id = ? AND e.owner_scope = ?""",
            (run_id, owner_scope),
        ).fetchone()
        if row is None or row["status"] != "pending":
            return None
        if ts > row["expires_at"]:
            connection.execute(
                """UPDATE human_escalations SET status = 'expired', decided_at = ?, decision_by = 'system'
                   WHERE run_id = ?""",
                (ts, run_id),
            )
            connection.execute(
                """INSERT INTO human_audit_log (run_id, owner_scope, action, actor, detail, created_at)
                   VALUES (?, ?, 'expired', 'system', 'Human review timed out.', ?)""",
                (run_id, owner_scope, ts),
            )
            connection.execute(
                """UPDATE workflow_runs
                   SET status = 'failed', current_stage = 'escalation',
                       error = 'Human review timed out before a decision was recorded.', updated_at = ?
                   WHERE run_id = ?""",
                (ts, run_id),
            )
            metrics.inc("human_escalations_total", help_text="Human escalation lifecycle events.", category=row["category"], event="expired")
            return {"status": "expired"}

        if decision == "approve":
            connection.execute(
                """UPDATE human_escalations
                   SET status = 'approved', decision_by = ?, decision_note = ?, decided_at = ?
                   WHERE run_id = ?""",
                (actor, note, ts, run_id),
            )
            connection.execute(
                """INSERT INTO human_audit_log (run_id, owner_scope, action, actor, detail, created_at)
                   VALUES (?, ?, 'approved', ?, ?, ?)""",
                (run_id, owner_scope, actor, note or "Approved for execution/resumption.", ts),
            )
            connection.execute(
                """INSERT INTO workflow_events (run_id, stage, status, detail, created_at)
                   VALUES (?, 'escalation', 'running', 'Human approval recorded; resuming workflow.', ?)""",
                (run_id, ts),
            )
            connection.execute(
                """UPDATE workflow_runs
                   SET status = 'queued', current_stage = 'escalation', error = NULL, updated_at = ?
                   WHERE run_id = ?""",
                (ts, run_id),
            )
            workspace = row["workspace_id"]
            if isinstance(workspace, str) and workspace.startswith(f"{owner_scope}:"):
                workspace = workspace[len(owner_scope) + 1:]
            metrics.inc("human_escalations_total", help_text="Human escalation lifecycle events.", category=row["category"], event="approved")
            return {
                "status": "approved",
                "question": row["question"],
                "session_id": row["session_id"],
                "workspace_id": workspace,
            }

        connection.execute(
            """UPDATE human_escalations
               SET status = 'rejected', decision_by = ?, decision_note = ?, decided_at = ?
               WHERE run_id = ?""",
            (actor, note, ts, run_id),
        )
        connection.execute(
            """INSERT INTO human_audit_log (run_id, owner_scope, action, actor, detail, created_at)
               VALUES (?, ?, 'rejected', ?, ?, ?)""",
            (run_id, owner_scope, actor, note or "Rejected by human reviewer.", ts),
        )
        connection.execute(
            """INSERT INTO workflow_events (run_id, stage, status, detail, created_at)
               VALUES (?, 'escalation', 'failed', 'Request rejected during human review.', ?)""",
            (run_id, ts),
        )
        connection.execute(
            """UPDATE workflow_runs
               SET status = 'failed', current_stage = 'escalation',
                   error = 'Request rejected during human review.', updated_at = ?
               WHERE run_id = ?""",
            (ts, run_id),
        )
        metrics.inc("human_escalations_total", help_text="Human escalation lifecycle events.", category=row["category"], event="rejected")
        return {"status": "rejected"}


def get_audit_log(store_path: Path, run_id: str, *, owner_scope: str) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(store_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """SELECT audit_id, run_id, action, actor, detail, created_at
               FROM human_audit_log WHERE run_id = ? AND owner_scope = ? ORDER BY audit_id""",
            (run_id, owner_scope),
        ).fetchall()
    return [dict(row) for row in rows]


def cancel_tracking_run(store_path: Path, run_id: str, *, owner_scope: str) -> bool:
    """Cancel an in-flight queued/running/awaiting_approval workflow run."""
    now = time.time()
    with closing(sqlite3.connect(store_path)) as connection, connection:
        updated = connection.execute(
            """UPDATE workflow_runs
               SET status = 'failed', current_stage = 'cancelled',
                   error = 'Request cancelled by caller.', updated_at = ?
               WHERE run_id = ? AND owner_scope = ? AND status IN ('queued', 'running', 'awaiting_approval')""",
            (now, run_id, owner_scope),
        )
        if not updated.rowcount:
            return False
        connection.execute(
            """INSERT INTO workflow_events (run_id, stage, status, detail, created_at)
               VALUES (?, 'cancelled', 'failed', 'Request cancelled by caller.', ?)""",
            (run_id, now),
        )
        metrics.inc("workflow_runs_total", help_text="Completed and failed workflow runs.", status="cancelled")
        return True


async def get_tracking_run_async(
    store_path: Path,
    run_id: str,
    *,
    owner_scope: str | None = None,
    documents_allowed: Callable[[str], bool] | None = None,
) -> dict[str, Any] | None:
    """Async non-blocking snapshot read for SSE streaming and status endpoints."""
    import aiosqlite

    async with aiosqlite.connect(store_path, timeout=5.0) as connection:
        connection.row_factory = aiosqlite.Row
        if owner_scope is None:
            async with connection.execute("SELECT * FROM workflow_runs WHERE run_id = ?", (run_id,)) as cursor:
                row = await cursor.fetchone()
        else:
            async with connection.execute(
                "SELECT * FROM workflow_runs WHERE run_id = ? AND owner_scope = ?", (run_id, owner_scope),
            ) as cursor:
                row = await cursor.fetchone()
        if row is None or (documents_allowed is not None and not documents_allowed(row["document_refs_json"])):
            return None
        async with connection.execute(
            """SELECT event_id, stage, status, detail, attempt, metadata_json, created_at
               FROM workflow_events WHERE run_id = ? ORDER BY event_id""",
            (run_id,),
        ) as cursor:
            events = await cursor.fetchall()
        async with connection.execute(
            "SELECT * FROM human_escalations WHERE run_id = ?", (run_id,),
        ) as cursor:
            escalation = await cursor.fetchone()
    return _format_tracking_run(row, events, escalation)



def record_run_feedback(
    store_path: Path,
    run_id: str,
    *,
    owner_scope: str,
    actor: str,
    rating: str,
    comment: str | None = None,
) -> dict[str, Any] | None:
    """Persist user feedback for a run owned by owner_scope and record feedback metrics."""
    now = time.time()
    safe_comment = redact_sensitive_text(comment[:500]) if comment else None
    with closing(sqlite3.connect(store_path)) as connection, connection:
        row = connection.execute(
            "SELECT run_id FROM workflow_runs WHERE run_id = ? AND owner_scope = ?",
            (run_id, owner_scope),
        ).fetchone()
        if row is None:
            return None
        connection.execute(
            """INSERT INTO run_feedback (run_id, owner_scope, actor, rating, comment, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(run_id) DO UPDATE SET
                   rating = excluded.rating, comment = excluded.comment,
                   actor = excluded.actor, updated_at = excluded.updated_at""",
            (run_id, owner_scope, actor, rating, safe_comment, now, now),
        )
    metrics.inc("user_feedback_total", help_text="User feedback ratings by outcome.", rating=rating)
    return {"run_id": run_id, "rating": rating, "comment": safe_comment, "updated_at": now}


def get_run_trace(
    store_path: Path,
    run_id: str,
    *,
    owner_scope: str | None = None,
) -> dict[str, Any] | None:
    """Return a sanitized end-to-end execution trace (run metadata, spans, and events)."""
    with closing(sqlite3.connect(store_path)) as connection:
        connection.row_factory = sqlite3.Row
        if owner_scope is None:
            run = connection.execute("SELECT * FROM workflow_runs WHERE run_id = ?", (run_id,)).fetchone()
        else:
            run = connection.execute(
                "SELECT * FROM workflow_runs WHERE run_id = ? AND owner_scope = ?",
                (run_id, owner_scope),
            ).fetchone()
        if run is None:
            return None
        spans = connection.execute(
            """SELECT span_id, correlation_id, span_name, stage, status,
                      started_at, ended_at, duration_ms, attributes_json, error
               FROM trace_spans WHERE run_id = ? ORDER BY started_at""",
            (run_id,),
        ).fetchall()
        events = connection.execute(
            """SELECT event_id, stage, status, detail, attempt, metadata_json, created_at
               FROM workflow_events WHERE run_id = ? ORDER BY event_id""",
            (run_id,),
        ).fetchall()
        feedback = connection.execute(
            "SELECT rating, comment, updated_at FROM run_feedback WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    return {
        "run_id": run["run_id"],
        "correlation_id": run["correlation_id"],
        "status": run["status"],
        "current_stage": run["current_stage"],
        "created_at": run["created_at"],
        "updated_at": run["updated_at"],
        "duration_ms": round(max(0.0, float(run["updated_at"]) - float(run["created_at"])) * 1000.0, 2),
        "tokens": {
            "prompt": run["prompt_tokens"] or 0,
            "completion": run["completion_tokens"] or 0,
            "total": run["total_tokens"] or 0,
        },
        "estimated_cost_usd": run["estimated_cost_usd"] or 0.0,
        "spans": [
            {
                "span_id": s["span_id"],
                "correlation_id": s["correlation_id"],
                "span_name": s["span_name"],
                "stage": s["stage"],
                "status": s["status"],
                "started_at": s["started_at"],
                "ended_at": s["ended_at"],
                "duration_ms": s["duration_ms"],
                "attributes": json.loads(s["attributes_json"]),
                "error": s["error"],
            }
            for s in spans
        ],
        "events": [
            {
                "id": e["event_id"],
                "stage": e["stage"],
                "status": e["status"],
                "detail": e["detail"],
                "attempt": e["attempt"],
                "metadata": json.loads(e["metadata_json"]),
                "created_at": e["created_at"],
            }
            for e in events
        ],
        "feedback": (
            {"rating": feedback["rating"], "comment": feedback["comment"], "updated_at": feedback["updated_at"]}
            if feedback is not None
            else None
        ),
    }
