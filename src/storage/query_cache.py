"""SQLite storage for validated SQL and answers tied to fresh result evidence."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any


def initialize_query_cache(store_path: Path) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.executescript("""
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
        CREATE TABLE IF NOT EXISTS question_context_cache (
            workspace_id TEXT NOT NULL,
            normalized_question TEXT NOT NULL,
            question TEXT NOT NULL,
            expires_at REAL NOT NULL,
            PRIMARY KEY (workspace_id, normalized_question)
        );
        CREATE INDEX IF NOT EXISTS question_context_cache_workspace_expiry
            ON question_context_cache(workspace_id, expires_at DESC);
        CREATE TABLE IF NOT EXISTS answer_cache (
            cache_key TEXT PRIMARY KEY,
            evidence_hash TEXT NOT NULL,
            answer TEXT NOT NULL,
            expires_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS answer_cache_expires_at ON answer_cache(expires_at);
        """)
        columns = {row[1] for row in connection.execute("PRAGMA table_info(answer_cache)")}
        if "evidence_hash" not in columns:
            connection.execute("ALTER TABLE answer_cache ADD COLUMN evidence_hash TEXT")


def normalize_question(question: str) -> str:
    if any(quote in question for quote in "'\"`"):
        return question.strip()
    return " ".join(question.split()).casefold()


def _cache_key(question: str, schema: str, model: str) -> tuple[str, str]:
    normalized_question = normalize_question(question)
    schema_hash = hashlib.sha256(schema.encode("utf-8")).hexdigest()
    material = f"{normalized_question}\0{schema_hash}\0{model.strip().casefold()}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest(), schema_hash


def get_cached_questions(store_path: Path, workspace_id: str, *, now: float | None = None) -> list[str]:
    checked_at = time.time() if now is None else now
    with closing(sqlite3.connect(store_path)) as connection:
        rows = connection.execute(
            """SELECT question FROM question_context_cache WHERE workspace_id = ? AND expires_at > ?
               ORDER BY expires_at DESC, normalized_question LIMIT 100""",
            (workspace_id, checked_at),
        )
        return [question for question, in rows]


def cache_question_context(
    store_path: Path, workspace_id: str, question: str, ttl_seconds: int, *, now: float | None = None,
) -> None:
    created_at = time.time() if now is None else now
    normalized = normalize_question(question)
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute("DELETE FROM question_context_cache WHERE expires_at <= ?", (created_at,))
        connection.execute(
            """INSERT INTO question_context_cache (workspace_id, normalized_question, question, expires_at)
               VALUES (?, ?, ?, ?) ON CONFLICT(workspace_id, normalized_question) DO UPDATE SET
                   question = excluded.question, expires_at = excluded.expires_at""",
            (workspace_id, normalized, question, created_at + ttl_seconds),
        )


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


def question_cache_key(question: str, schema: str, model_scope: str) -> str:
    """Identify a question within its workspace, context, model, and schema."""
    key, _ = _cache_key(question, schema, model_scope)
    return key


def answer_evidence_hash(sql: str, results: dict[str, Any]) -> str:
    """Check that the cached answer describes the validated SQL and its fresh rows."""
    content = json.dumps(
        [sql, results],
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def get_cached_answer(
    store_path: Path, key: str, evidence_hash: str, *, now: float | None = None,
) -> str | None:
    checked_at = time.time() if now is None else now
    with closing(sqlite3.connect(store_path)) as connection:
        row = connection.execute(
            "SELECT answer FROM answer_cache WHERE cache_key = ? AND evidence_hash = ? AND expires_at > ?",
            (key, evidence_hash, checked_at),
        ).fetchone()
    return row[0] if row is not None else None


def cache_answer(
    store_path: Path, key: str, evidence_hash: str, answer: str, ttl_seconds: int, *, now: float | None = None,
) -> None:
    created_at = time.time() if now is None else now
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute("DELETE FROM answer_cache WHERE expires_at <= ?", (created_at,))
        connection.execute(
            """INSERT INTO answer_cache (cache_key, evidence_hash, answer, expires_at) VALUES (?, ?, ?, ?)
               ON CONFLICT(cache_key) DO UPDATE SET
                   evidence_hash = excluded.evidence_hash, answer = excluded.answer, expires_at = excluded.expires_at""",
            (key, evidence_hash, answer, created_at + ttl_seconds),
        )
