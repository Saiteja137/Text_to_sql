"""Read short-term and long-term conversation memory from SQLite."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MemoryTurn:
    question: str
    sql: str | None


def recent_turns(path: Path, workspace_id: str, session_id: str, run_id: str) -> Generator[MemoryTurn, None, None]:
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("""
            SELECT t.question, CASE WHEN r.status = 'completed' THEN r.sql END
            FROM chat_turns t JOIN chat_sessions s USING (session_id) JOIN workflow_runs r USING (run_id)
            WHERE s.workspace_id = ? AND t.session_id = ? AND t.run_id != ?
              AND (r.status != 'completed' OR NULLIF(r.sql, '') IS NOT NULL)
            ORDER BY t.turn_id DESC
        """, (workspace_id, session_id, run_id))
        for row in rows:
            yield MemoryTurn(*row)


def saved_turns(path: Path, workspace_id: str, run_id: str, limit: int = 300) -> list[MemoryTurn]:
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("""
            SELECT t.question, r.sql
            FROM chat_turns t JOIN chat_sessions s USING (session_id) JOIN workflow_runs r USING (run_id)
            WHERE s.workspace_id = ? AND t.run_id != ? AND r.status = 'completed' AND NULLIF(r.sql, '') IS NOT NULL
            ORDER BY t.turn_id DESC LIMIT ?
        """, (workspace_id, run_id, limit))
        return [MemoryTurn(*row) for row in rows]
