"""SQLite storage for validated SQL mappings."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from contextlib import closing
from pathlib import Path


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
        """)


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
