"""Read and prune short-term and long-term conversation memory from SQLite."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MemoryTurn:
    question: str
    sql: str | None
    answer_summary: str | None = None
    document_refs: str | None = None


def _answer_excerpt(answer: str | None) -> str | None:
    if not answer:
        return None
    line = " ".join(answer.split())
    return line[:240] if line else None


def recent_routing_questions(
    path: Path, workspace_id: str, session_id: str, run_id: str,
    *, retention_seconds: int = 0, now: float | None = None,
) -> tuple[str, ...]:
    """Get recent completed questions from this conversation before consulting semantic memory."""
    cutoff = (time.time() if now is None else now) - retention_seconds if retention_seconds > 0 else 0.0
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("""
            SELECT t.question
            FROM chat_turns t JOIN chat_sessions s USING (session_id) JOIN workflow_runs r USING (run_id)
            WHERE s.workspace_id = ? AND t.session_id = ? AND t.run_id != ? AND r.status = 'completed'
              AND r.created_at >= ?
            ORDER BY t.turn_id DESC LIMIT 6
        """, (workspace_id, session_id, run_id, cutoff))
        return tuple(question for question, in rows)


def recent_turns(
    path: Path, workspace_id: str, session_id: str, run_id: str,
    *, limit: int = 50, retention_seconds: int = 0, now: float | None = None,
) -> Generator[MemoryTurn, None, None]:
    cutoff = (time.time() if now is None else now) - retention_seconds if retention_seconds > 0 else 0.0
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("""
            SELECT t.question,
                   CASE WHEN r.status = 'completed' THEN r.sql END,
                   CASE WHEN r.status = 'completed' THEN r.answer END,
                   CASE WHEN r.status = 'completed' THEN r.document_refs_json END
            FROM chat_turns t JOIN chat_sessions s USING (session_id) JOIN workflow_runs r USING (run_id)
            WHERE s.workspace_id = ? AND t.session_id = ? AND t.run_id != ?
              AND r.created_at >= ?
              AND (r.status != 'completed' OR NULLIF(r.sql, '') IS NOT NULL OR (r.document_refs_json IS NOT NULL AND r.document_refs_json != '[]'))
            ORDER BY t.turn_id DESC LIMIT ?
        """, (workspace_id, session_id, run_id, cutoff, limit))
        for question, sql, answer, doc_refs in rows:
            yield MemoryTurn(question, sql, _answer_excerpt(answer), doc_refs if doc_refs and doc_refs != "[]" else None)


def saved_turns(
    path: Path, workspace_id: str, run_id: str, limit: int = 300,
    *, retention_seconds: int = 0, now: float | None = None,
) -> list[MemoryTurn]:
    cutoff = (time.time() if now is None else now) - retention_seconds if retention_seconds > 0 else 0.0
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("""
            SELECT t.question, r.sql
            FROM chat_turns t JOIN chat_sessions s USING (session_id) JOIN workflow_runs r USING (run_id)
            WHERE s.workspace_id = ? AND t.run_id != ? AND r.status = 'completed'
              AND NULLIF(r.sql, '') IS NOT NULL AND r.created_at >= ?
            ORDER BY t.turn_id DESC LIMIT ?
        """, (workspace_id, run_id, cutoff, limit))
        return [MemoryTurn(*row) for row in rows]


def prune_expired_memory(path: Path, retention_seconds: int, *, now: float | None = None) -> int:
    """Remove expired sessions and their turns older than retention_seconds."""
    if retention_seconds <= 0:
        return 0
    cutoff = (time.time() if now is None else now) - retention_seconds
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "DELETE FROM chat_turns WHERE session_id IN (SELECT session_id FROM chat_sessions WHERE updated_at <= ?)",
            (cutoff,),
        )
        deleted = db.execute("DELETE FROM chat_sessions WHERE updated_at <= ?", (cutoff,)).rowcount
    return int(deleted or 0)
