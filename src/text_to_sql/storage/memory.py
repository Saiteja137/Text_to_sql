"""Read workspace-scoped memory and persist local embeddings in SQLite."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from struct import pack, unpack


@dataclass(frozen=True)
class MemoryTurn:
    question: str
    sql: str | None
    answer: str | None


@dataclass(frozen=True)
class MemoryCandidate:
    turn_id: int
    turn: MemoryTurn
    embedding: tuple[float, ...] | None


def initialize_memory_store(path: Path) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS chat_embeddings (
                turn_id INTEGER NOT NULL REFERENCES chat_turns(turn_id),
                model TEXT NOT NULL,
                embedding BLOB NOT NULL,
                PRIMARY KEY (turn_id, model)
            )
        """)


def recent_turns(path: Path, workspace_id: str, session_id: str, run_id: str) -> Generator[MemoryTurn, None, None]:
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("""
            SELECT t.question, CASE WHEN r.status = 'completed' THEN r.sql END, r.answer
            FROM chat_turns t JOIN chat_sessions s USING (session_id) JOIN workflow_runs r USING (run_id)
            WHERE s.workspace_id = ? AND t.session_id = ? AND t.run_id != ?
            ORDER BY t.turn_id DESC
        """, (workspace_id, session_id, run_id))
        for row in rows:
            yield MemoryTurn(*row)


def load_memory_candidates(
    path: Path, workspace_id: str, run_id: str, model: str, limit: int = 300,
) -> list[MemoryCandidate]:
    with closing(sqlite3.connect(path)) as db:
        rows = db.execute("""
            SELECT t.turn_id, t.question, r.sql, r.answer, e.embedding
            FROM chat_turns t JOIN chat_sessions s USING (session_id) JOIN workflow_runs r USING (run_id)
            LEFT JOIN chat_embeddings e ON e.turn_id = t.turn_id AND e.model = ?
            WHERE s.workspace_id = ? AND t.run_id != ? AND r.status = 'completed' AND r.sql IS NOT NULL
            ORDER BY t.turn_id DESC LIMIT ?
        """, (model, workspace_id, run_id, limit))
        return [
            MemoryCandidate(turn_id, MemoryTurn(question, sql, answer), _decode(embedding))
            for turn_id, question, sql, answer, embedding in rows
        ]


def _decode(blob: bytes | None) -> tuple[float, ...] | None:
    if not blob or len(blob) % 4:
        return None
    return unpack(f"<{len(blob) // 4}f", blob)


def save_embeddings(path: Path, model: str, embeddings: dict[int, list[float]]) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.executemany("""
            INSERT INTO chat_embeddings (turn_id, model, embedding) VALUES (?, ?, ?)
            ON CONFLICT (turn_id, model) DO UPDATE SET embedding = excluded.embedding
        """, ((key, model, pack(f"<{len(vector)}f", *vector)) for key, vector in embeddings.items()))
