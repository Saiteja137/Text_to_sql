"""SQLite storage for validated SQL and answers tied to fresh result evidence."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import unicodedata
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from ..agents.contracts import SqlResultsPayload
from ..observability.metrics import metrics

DEFAULT_CACHE_VERSION = "v2"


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
            expires_at REAL NOT NULL,
            cache_version TEXT NOT NULL DEFAULT 'v2',
            source_deps_json TEXT NOT NULL DEFAULT '[]'
        );
        CREATE INDEX IF NOT EXISTS answer_cache_expires_at ON answer_cache(expires_at);
        """)
        columns = {row[1] for row in connection.execute("PRAGMA table_info(answer_cache)")}
        if "evidence_hash" not in columns:
            connection.execute("ALTER TABLE answer_cache ADD COLUMN evidence_hash TEXT")
        if "cache_version" not in columns:
            connection.execute("ALTER TABLE answer_cache ADD COLUMN cache_version TEXT NOT NULL DEFAULT 'v2'")
        if "source_deps_json" not in columns:
            connection.execute("ALTER TABLE answer_cache ADD COLUMN source_deps_json TEXT NOT NULL DEFAULT '[]'")


def language_tag(text: str) -> str:
    """Derive a coarse script/language tag so cross-language queries never collide."""
    scripts = sorted({
        unicodedata.name(ch, "").split()[0]
        for ch in text
        if ch.isalpha()
    })
    return "+".join(scripts) if scripts else "NONE"


def normalize_question(question: str) -> str:
    if any(quote in question for quote in "'\"`"):
        return question.strip()
    return " ".join(question.split()).casefold()


def _cache_key(
    question: str, schema: str, model: str, *, cache_version: str = DEFAULT_CACHE_VERSION,
) -> tuple[str, str]:
    normalized_question = normalize_question(question)
    schema_hash = hashlib.sha256(schema.encode("utf-8")).hexdigest()
    lang = language_tag(question)
    material = f"{cache_version}\0{lang}\0{normalized_question}\0{schema_hash}\0{model.strip().casefold()}"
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
    cache_version: str = DEFAULT_CACHE_VERSION,
) -> str | None:
    """Return a non-expired generated query and record the cache hit."""
    checked_at = time.time() if now is None else now
    key, _ = _cache_key(question, schema, model, cache_version=cache_version)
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
            metrics.inc("cache_requests_total", help_text="Cache lookups by type and outcome.", cache_type="sql", outcome="miss")
            return None
        connection.execute(
            "UPDATE query_cache SET hit_count = hit_count + 1, last_hit_at = ? "
            "WHERE cache_key = ?",
            (checked_at, key),
        )
    metrics.inc("cache_requests_total", help_text="Cache lookups by type and outcome.", cache_type="sql", outcome="hit")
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
    cache_version: str = DEFAULT_CACHE_VERSION,
) -> None:
    """Persist a validated question-to-SQL mapping."""
    created_at = time.time() if now is None else now
    key, schema_hash = _cache_key(question, schema, model, cache_version=cache_version)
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


def question_cache_key(
    question: str, schema: str, model_scope: str, *, cache_version: str = DEFAULT_CACHE_VERSION,
) -> str:
    """Identify a question within its workspace, context, model, language, version, and schema."""
    key, _ = _cache_key(question, schema, model_scope, cache_version=cache_version)
    return key


def answer_evidence_hash(sql: str, results: SqlResultsPayload) -> str:
    """Check that the cached answer describes the validated SQL and its fresh rows."""
    content = json.dumps(
        [sql, results],
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def get_cached_answer(
    store_path: Path, key: str, evidence_hash: str, *, now: float | None = None,
    cache_version: str = DEFAULT_CACHE_VERSION,
    dependencies_valid: Callable[[str], bool] | None = None,
) -> str | None:
    checked_at = time.time() if now is None else now
    with closing(sqlite3.connect(store_path)) as connection:
        row = connection.execute(
            """SELECT answer, source_deps_json FROM answer_cache
               WHERE cache_key = ? AND evidence_hash = ? AND cache_version = ? AND expires_at > ?""",
            (key, evidence_hash, cache_version, checked_at),
        ).fetchone()
    if row is None:
        metrics.inc("cache_requests_total", help_text="Cache lookups by type and outcome.", cache_type="answer", outcome="miss")
        return None
    answer, deps_json = row[0], row[1]
    if dependencies_valid is not None and deps_json != "[]" and not dependencies_valid(deps_json):
        metrics.inc("cache_requests_total", help_text="Cache lookups by type and outcome.", cache_type="answer", outcome="miss")
        return None
    metrics.inc("cache_requests_total", help_text="Cache lookups by type and outcome.", cache_type="answer", outcome="hit")
    return answer


def cache_answer(
    store_path: Path, key: str, evidence_hash: str, answer: str, ttl_seconds: int, *, now: float | None = None,
    cache_version: str = DEFAULT_CACHE_VERSION,
    source_deps: list[list[str]] | tuple[tuple[str, str], ...] = (),
) -> None:
    created_at = time.time() if now is None else now
    deps_json = json.dumps(list(source_deps), ensure_ascii=False)
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute("DELETE FROM answer_cache WHERE expires_at <= ?", (created_at,))
        connection.execute(
            """INSERT INTO answer_cache (cache_key, evidence_hash, answer, expires_at, cache_version, source_deps_json)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(cache_key) DO UPDATE SET
                   evidence_hash = excluded.evidence_hash, answer = excluded.answer,
                   expires_at = excluded.expires_at, cache_version = excluded.cache_version,
                   source_deps_json = excluded.source_deps_json""",
            (key, evidence_hash, answer, created_at + ttl_seconds, cache_version, deps_json),
        )


def invalidate_cache_for_scope(store_path: Path, scope_prefix: str) -> None:
    """Invalidate question context and SQL cache entries for a user/workspace scope."""
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute("DELETE FROM question_context_cache WHERE workspace_id LIKE ?", (f"{scope_prefix}%",))
        connection.execute("DELETE FROM query_cache WHERE model LIKE ?", (f"%{scope_prefix}%",))


def invalidate_cache_for_schema(store_path: Path, schema_hash: str) -> None:
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute("DELETE FROM query_cache WHERE schema_hash = ?", (schema_hash,))


def invalidate_cache_for_document(store_path: Path, document_id: str) -> None:
    """Invalidate cached answers that depend on a given document ID."""
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute(
            """DELETE FROM answer_cache
               WHERE EXISTS (
                   SELECT 1 FROM json_each(source_deps_json) AS dep
                   WHERE json_extract(dep.value, '$[0]') = ?
               )""",
            (document_id,),
        )


def invalidate_all_caches(store_path: Path) -> None:
    with closing(sqlite3.connect(store_path)) as connection, connection:
        connection.execute("DELETE FROM query_cache")
        connection.execute("DELETE FROM question_context_cache")
        connection.execute("DELETE FROM answer_cache")
