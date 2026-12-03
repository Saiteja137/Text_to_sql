"""Persistent chat sessions and turns."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from uuid import uuid4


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
                question TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS chat_turns_session
                ON chat_turns(session_id, turn_id);
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                session_id TEXT NOT NULL REFERENCES chat_sessions(session_id),
                workspace_id TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                turn_count INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL,
                PRIMARY KEY (session_id, workspace_id)
            );
        """)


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
        "INSERT INTO chat_turns (session_id, run_id, question) VALUES (?, ?, ?)",
        (session_id, run_id, question),
    )


def get_conversation(
    path: Path, workspace_id: str, session_id: str, *, owner_scope: str | None = None,
    documents_allowed: Callable[[str], bool] | None = None,
) -> dict | None:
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
            """SELECT t.question, r.run_id, r.status, r.sql, r.error, r.results_json, r.answer, r.answer_draft,
                      r.created_at, r.updated_at, r.prompt_tokens, r.completion_tokens, r.total_tokens,
                      r.context_json, r.document_refs_json
               FROM chat_turns t JOIN workflow_runs r USING (run_id)
               WHERE t.session_id = ? AND r.owner_scope = ? ORDER BY t.turn_id""",
            (session_id, owner_scope or workspace_id),
        )
        messages = []
        for row in turns:
            message = dict(row)
            references = message.pop("document_refs_json")
            if documents_allowed is not None and not documents_allowed(references):
                continue
            results = message.pop("results_json")
            message["results"] = json.loads(results) if results else None
            context = message.pop("context_json")
            message["context"] = json.loads(context) if context else None
            messages.append(message)
    return {**dict(session), "turns": messages}


def get_conversation_summary(path: Path, workspace_id: str, session_id: str) -> str | None:
    with closing(sqlite3.connect(path)) as connection:
        row = connection.execute(
            "SELECT summary_text FROM conversation_summaries WHERE session_id = ? AND workspace_id = ?",
            (session_id, workspace_id),
        ).fetchone()
    return str(row[0]) if row is not None else None


def save_conversation_summary(
    path: Path, workspace_id: str, session_id: str, summary_text: str, turn_count: int,
) -> None:
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            """INSERT INTO conversation_summaries (session_id, workspace_id, summary_text, turn_count, updated_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(session_id, workspace_id) DO UPDATE SET
                   summary_text = excluded.summary_text,
                   turn_count = excluded.turn_count,
                   updated_at = excluded.updated_at""",
            (session_id, workspace_id, summary_text, turn_count, time.time()),
        )
