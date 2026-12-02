from __future__ import annotations

import json
import re
import sqlite3
import time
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
    connection: sqlite3.Connection, session_id: str, workspace_id: str, run_id: str, question: str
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
            """SELECT t.question, r.run_id, r.status, r.sql, r.error, r.results_json
               FROM chat_turns t JOIN workflow_runs r USING (run_id)
               WHERE t.session_id = ? ORDER BY t.turn_id""",
            (session_id,),
        )
        messages = []
        for row in turns:
            message = dict(row)
            results = message.pop("results_json")
            message["results"] = json.loads(results) if results else None
            messages.append(message)
    return {**dict(session), "turns": messages}


def _search_terms(question: str) -> set[str]:
    ignored = {"the", "and", "for", "with", "what", "show", "from", "many", "give", "please", "list"}
    return {
        word.rstrip("s") for word in re.findall(r"[^\W_]+", question.casefold())
        if (len(word) > 2 or word.isdecimal()) and word not in ignored
    }


def retrieve_memory(
    path: Path, workspace_id: str, session_id: str, run_id: str, question: str
) -> tuple[str, str]:
    """Return recent dialogue and relevant successful examples, without result rows."""
    with closing(sqlite3.connect(path)) as connection:
        recent = connection.execute(
            """SELECT t.question, CASE WHEN r.status = 'completed' THEN r.sql END
               FROM chat_turns t JOIN workflow_runs r USING (run_id)
               WHERE t.session_id = ? AND t.run_id != ? ORDER BY t.turn_id DESC LIMIT 4""",
            (session_id, run_id),
        ).fetchall()
        candidates = connection.execute(
            """SELECT t.question, r.sql FROM chat_turns t
               JOIN chat_sessions s USING (session_id) JOIN workflow_runs r USING (run_id)
               WHERE s.workspace_id = ? AND r.status = 'completed' AND r.sql IS NOT NULL
               ORDER BY t.turn_id DESC LIMIT 300""",
            (workspace_id,),
        ).fetchall()
    terms = _search_terms(question)
    recent_questions = {item[0].casefold() for item in recent}
    ranked = []
    for previous, sql in candidates:
        previous_terms = _search_terms(previous)
        overlap = terms & previous_terms
        if overlap and previous.casefold() not in recent_questions:
            ranked.append((len(overlap) / len(terms | previous_terms), previous, sql))
    examples = []
    for score, previous, sql in sorted(ranked, key=lambda item: item[0], reverse=True):
        if score >= 0.25 and previous.casefold() not in recent_questions:
            examples.append((previous, sql))
            recent_questions.add(previous.casefold())
            if len(examples) == 3:
                break

    def serialize(items: list) -> str:
        return json.dumps(
            [{"question": q, "sql": sql[:1500] if sql else None} for q, sql in items],
            ensure_ascii=False,
        ) if items else ""

    return serialize(list(reversed(recent))), serialize(examples)
