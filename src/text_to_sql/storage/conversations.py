"""Persistent chat sessions and turns."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4


@dataclass(frozen=True)
class PreviousResponse:
    sql: str
    results: dict[str, Any] | None
    answer: str | None


def initialize_conversations(path: Path) -> None:
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                title TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS chat_sessions_workspace
                ON chat_sessions(workspace_id, updated_at);
            CREATE TABLE IF NOT EXISTS chat_turns (
                turn_id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES chat_sessions(session_id),
                run_id TEXT NOT NULL UNIQUE REFERENCES workflow_runs(run_id),
                question TEXT NOT NULL,
                user_name TEXT
            );
            CREATE INDEX IF NOT EXISTS chat_turns_session
                ON chat_turns(session_id, turn_id);
        """)
        columns = {row[1] for row in connection.execute("PRAGMA table_info(chat_turns)")}
        if "user_name" not in columns:
            connection.execute("ALTER TABLE chat_turns ADD COLUMN user_name TEXT")


def create_session(path: Path, workspace_id: str) -> dict:
    session = {"session_id": uuid4().hex, "title": "New conversation", "updated_at": time.time()}
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "INSERT INTO chat_sessions VALUES (?, ?, ?, ?)",
            (session["session_id"], workspace_id, session["title"], session["updated_at"]),
        )
    return session


def list_sessions(path: Path, workspace_id: str) -> list[dict]:
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(
            """SELECT session_id, title, updated_at FROM chat_sessions
               WHERE workspace_id = ? ORDER BY updated_at DESC, session_id""",
            (workspace_id,),
        )]


def append_turn(
    connection: sqlite3.Connection, session_id: str, workspace_id: str, run_id: str, question: str,
    user_name: str | None = None,
) -> None:
    words = " ".join(question.split())
    title = words if len(words) <= 52 else words[:51].rstrip() + "…"
    updated = connection.execute(
        """UPDATE chat_sessions
           SET title = CASE WHEN NOT EXISTS (
               SELECT 1 FROM chat_turns WHERE session_id = chat_sessions.session_id
           ) THEN ? ELSE title END, updated_at = ?
           WHERE session_id = ? AND workspace_id = ?""",
        (title, time.time(), session_id, workspace_id),
    )
    if not updated.rowcount:
        raise LookupError("Conversation not found.")
    connection.execute(
        "INSERT INTO chat_turns (session_id, run_id, question, user_name) VALUES (?, ?, ?, ?)",
        (session_id, run_id, question, user_name),
    )


def get_conversation(path: Path, workspace_id: str, session_id: str) -> dict | None:
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        session = connection.execute(
            """SELECT session_id, title, updated_at FROM chat_sessions
               WHERE workspace_id = ? AND session_id = ?""",
            (workspace_id, session_id),
        ).fetchone()
        if session is None:
            return None
        turns = connection.execute(
            """SELECT t.question, t.user_name, r.run_id, r.status, r.sql, r.error, r.results_json, r.answer, r.answer_draft,
                      r.created_at, r.updated_at, r.prompt_tokens, r.completion_tokens, r.total_tokens,
                      r.context_json
               FROM chat_turns t JOIN workflow_runs r USING (run_id)
               WHERE t.session_id = ? ORDER BY t.turn_id""",
            (session_id,),
        )
        messages = []
        for row in turns:
            message = dict(row)
            results = message.pop("results_json")
            message["results"] = json.loads(results) if results else None
            context = message.pop("context_json")
            message["context"] = json.loads(context) if context else None
            messages.append(message)
    return {**dict(session), "turns": messages}


def get_previous_repeat(
    path: Path, workspace_id: str, session_id: str, run_id: str, question: str, ttl_seconds: int,
) -> PreviousResponse | None:
    """Return the immediately preceding completed turn when its question matches exactly."""
    with closing(sqlite3.connect(path)) as connection:
        row = connection.execute(
            """SELECT t.question, r.status, r.sql, r.results_json, r.answer, r.updated_at
               FROM chat_turns t JOIN chat_sessions s USING (session_id)
               JOIN workflow_runs r USING (run_id)
               WHERE t.session_id = ? AND s.workspace_id = ?
                 AND t.turn_id < (SELECT turn_id FROM chat_turns WHERE run_id = ?)
               ORDER BY t.turn_id DESC LIMIT 1""",
            (session_id, workspace_id, run_id),
        ).fetchone()
    if row is None:
        return None
    previous_question, status, sql, results, answer, updated_at = row
    if previous_question != question or status != "completed" or not sql or time.time() - updated_at >= ttl_seconds:
        return None
    return PreviousResponse(sql, json.loads(results) if results else None, answer)
