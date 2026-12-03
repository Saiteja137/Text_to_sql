"""Dedicated SQLite vector index and atomic document publication."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Literal

import sqlite_vec

from ..agents.contracts import DocumentFilters
from ..agents.execution_budget import remaining_seconds
from ..retrieval.documents.parsers import TextBlock


APPLICATION_ID = 0x444F4353  # DOCS
IngestionStatus = Literal["indexed", "duplicate", "unchanged", "permissions_updated"]


def current_documents_allowed(path: Path, references: str, principals: Sequence[str]) -> bool:
    """Check current version and ACL before returning a run that used these documents."""
    if references == "[]":
        return True
    if not principals:
        return False
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=1)) as db:
            if db.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID:
                return False
            return db.execute("""
                SELECT NOT EXISTS (
                    SELECT 1 FROM json_each(?) AS ref WHERE NOT EXISTS (
                        SELECT 1 FROM documents d
                        WHERE d.document_id = json_extract(ref.value, '$[0]')
                          AND CAST(d.version AS TEXT) = json_extract(ref.value, '$[1]')
                          AND EXISTS (SELECT 1 FROM json_each(d.permissions) p JOIN json_each(?) g ON p.value = g.value)
                    )
                )
            """, (references, json.dumps(principals))).fetchone()[0] == 1
    except (OSError, sqlite3.Error):
        return False


@dataclass(frozen=True)
class Artifact:
    artifact_id: str
    content_hash: str
    embedding_revision: str


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    source_id: str
    relative_path: str
    artifact: Artifact
    version: int
    permissions: tuple[str, ...]
    ingested_at: str

    @property
    def filename(self) -> str:
        return PurePosixPath(self.relative_path).name


@dataclass(frozen=True)
class EmbeddedChunk:
    block: TextBlock
    vector: Sequence[float]


@dataclass(frozen=True)
class IndexedChunk:
    document: DocumentRecord
    chunk_id: str
    block: TextBlock


@dataclass(frozen=True)
class SearchCandidate:
    chunk: IndexedChunk
    cosine: float | None
    dense_rank: int | None
    keyword_rank: int | None


class IndexConflictError(RuntimeError):
    pass


def _document_from_row(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(
        row["document_id"], row["source_id"], row["relative_path"],
        Artifact(row["artifact_id"], row["content_hash"], row["embedding_revision"]),
        row["version"], tuple(json.loads(row["permissions"])), row["ingested_at"],
    )


class DocumentIndex:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            application_id = db.execute("PRAGMA application_id").fetchone()[0]
            if application_id not in (0, APPLICATION_ID) or (
                application_id == 0 and db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
            ):
                raise ValueError("DOCUMENT_INDEX_PATH must identify a separate document index database.")
            db.executescript(f"""
                BEGIN IMMEDIATE;
                PRAGMA application_id = {APPLICATION_ID};
                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    embedding_revision TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id),
                    version INTEGER NOT NULL,
                    permissions TEXT NOT NULL,
                    ingested_at TEXT NOT NULL,
                    UNIQUE (source_id, relative_path)
                );
                CREATE INDEX IF NOT EXISTS documents_artifact ON documents(artifact_id);
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY,
                    chunk_id TEXT NOT NULL UNIQUE,
                    artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id),
                    ordinal INTEGER NOT NULL,
                    page_number INTEGER,
                    section TEXT,
                    text TEXT NOT NULL,
                    UNIQUE (artifact_id, ordinal)
                );
                CREATE TABLE IF NOT EXISTS vector_config (
                    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
                    dimensions INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS source_sync_status (
                    source_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    last_success_at TEXT,
                    indexed_count INTEGER NOT NULL DEFAULT 0,
                    unchanged_count INTEGER NOT NULL DEFAULT 0,
                    deleted_count INTEGER NOT NULL DEFAULT 0,
                    failed_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT
                );
            """)
            self._initialize_keywords(db)

    @staticmethod
    def _initialize_keywords(db: sqlite3.Connection) -> None:
        exists = db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'document_keywords'").fetchone()
        if exists:
            return
        db.execute("""
            CREATE VIRTUAL TABLE document_keywords USING fts5(
                text, section, content='document_chunks', content_rowid='id', tokenize='porter unicode61'
            )
        """)
        db.execute("""
            CREATE TRIGGER document_keyword_insert AFTER INSERT ON document_chunks BEGIN
                INSERT INTO document_keywords(rowid, text, section) VALUES (new.id, new.text, new.section);
            END
        """)
        db.execute("""
            CREATE TRIGGER document_keyword_delete AFTER DELETE ON document_chunks BEGIN
                INSERT INTO document_keywords(document_keywords, rowid, text, section)
                VALUES ('delete', old.id, old.text, old.section);
            END
        """)
        db.execute("INSERT INTO document_keywords(document_keywords) VALUES ('rebuild')")

    @contextmanager
    def _connect(self, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
        path = f"{self.path.as_uri()}?mode=ro" if read_only else self.path
        remaining = remaining_seconds()
        db = sqlite3.connect(path, uri=read_only, timeout=10 if remaining is None else min(10, remaining))
        try:
            db.row_factory = sqlite3.Row
            if remaining is not None:
                db.set_progress_handler(lambda: int(remaining_seconds() == 0), 1000)
            db.execute("PRAGMA foreign_keys = ON")
            try:
                db.enable_load_extension(True)
                try:
                    sqlite_vec.load(db)
                finally:
                    db.enable_load_extension(False)
            except (AttributeError, OSError, sqlite3.Error) as exc:
                raise RuntimeError("Could not load sqlite-vec. Use a Python SQLite build that supports extensions.") from exc
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _document(db: sqlite3.Connection, source_id: str, path: str) -> DocumentRecord | None:
        row = db.execute("""
            SELECT * FROM documents JOIN artifacts USING (artifact_id)
            WHERE source_id = ? AND relative_path = ?
        """, (source_id, path)).fetchone()
        return _document_from_row(row) if row is not None else None

    def document(self, source_id: str, path: str) -> DocumentRecord | None:
        with self._connect() as db:
            return self._document(db, source_id, path)

    def has_artifact(self, artifact_id: str) -> bool:
        with self._connect() as db:
            return self._has_artifact(db, artifact_id)

    @staticmethod
    def _has_artifact(db: sqlite3.Connection, artifact_id: str) -> bool:
        return db.execute("SELECT 1 FROM artifacts WHERE artifact_id = ?", (artifact_id,)).fetchone() is not None

    @staticmethod
    def _store_artifact(db: sqlite3.Connection, artifact: Artifact, chunks: Sequence[EmbeddedChunk]) -> None:
        if not chunks:
            raise IndexConflictError("Reusable content is no longer indexed. Retry ingestion.")
        dims = len(chunks[0].vector)
        if not 1 <= dims <= 4096:
            raise ValueError("Embedding dimensions must be between 1 and 4096.")
        saved = db.execute("SELECT dimensions FROM vector_config WHERE singleton = 1").fetchone()
        if saved is None:
            db.execute("INSERT INTO vector_config VALUES (1, ?)", (dims,))
            db.execute(
                f"CREATE VIRTUAL TABLE document_vectors USING vec0(embedding float[{dims}] distance_metric=cosine)"
            )
        elif dims != saved[0]:
            raise ValueError("Embedding dimensions changed. Use a new DOCUMENT_INDEX_PATH for this model.")
        db.execute(
            "INSERT INTO artifacts VALUES (?, ?, ?)",
            (artifact.artifact_id, artifact.content_hash, artifact.embedding_revision),
        )
        for ordinal, chunk in enumerate(chunks):
            vector = chunk.vector
            if len(vector) != dims or not all(math.isfinite(v) for v in vector) or not any(vector):
                raise ValueError("Embedding model returned an invalid vector.")
            row = db.execute("""
                INSERT INTO document_chunks (chunk_id, artifact_id, ordinal, page_number, section, text)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (f"{artifact.artifact_id}:{ordinal}", artifact.artifact_id, ordinal,
                  chunk.block.page_number, chunk.block.section, chunk.block.text))
            db.execute(
                "INSERT INTO document_vectors (rowid, embedding) VALUES (?, ?)",
                (row.lastrowid, sqlite_vec.serialize_float32(vector)),
            )

    def publish(
        self, source_id: str, path: str, artifact: Artifact, permissions: tuple[str, ...],
        chunks: Sequence[EmbeddedChunk], *, expected: DocumentRecord | None,
    ) -> tuple[DocumentRecord, IngestionStatus]:
        """Commit vectors, metadata and the active version in a single transaction."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = self._document(db, source_id, path)
            if current and current.artifact == artifact and current.permissions == permissions:
                return current, "unchanged"
            if current != expected:
                raise IndexConflictError("Document changed during ingestion. Retry with the latest source permissions.")
            existing = self._has_artifact(db, artifact.artifact_id)
            if not existing:
                self._store_artifact(db, artifact, chunks)
            version = 1 if current is None else current.version + int(current.artifact.content_hash != artifact.content_hash)
            document = DocumentRecord(
                hashlib.sha256(f"{source_id}\0{path}".encode()).hexdigest(),
                source_id, path, artifact, version, permissions, datetime.now(timezone.utc).isoformat(),
            )
            db.execute("""
                INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id, relative_path) DO UPDATE SET
                    artifact_id = excluded.artifact_id, version = excluded.version,
                    permissions = excluded.permissions, ingested_at = excluded.ingested_at
            """, (document.document_id, source_id, path, artifact.artifact_id, version,
                  json.dumps(permissions), document.ingested_at))
            if current and current.artifact != artifact:
                self._remove_unreferenced_artifact(db, current.artifact.artifact_id)
            if current and current.artifact == artifact:
                return document, "permissions_updated"
            return document, "duplicate" if existing else "indexed"

    @staticmethod
    def _remove_unreferenced_artifact(db: sqlite3.Connection, artifact_id: str) -> None:
        if db.execute("SELECT 1 FROM documents WHERE artifact_id = ? LIMIT 1", (artifact_id,)).fetchone():
            return
        rows = db.execute("SELECT id FROM document_chunks WHERE artifact_id = ?", (artifact_id,)).fetchall()
        db.executemany("DELETE FROM document_vectors WHERE rowid = ?", rows)
        db.execute("DELETE FROM document_chunks WHERE artifact_id = ?", (artifact_id,))
        db.execute("DELETE FROM artifacts WHERE artifact_id = ?", (artifact_id,))

    def list_documents(self, source_id: str) -> list[DocumentRecord]:
        with self._connect() as db:
            rows = db.execute(
                """SELECT d.*, a.content_hash, a.embedding_revision
                   FROM documents d JOIN artifacts a USING (artifact_id)
                   WHERE d.source_id = ? ORDER BY d.relative_path""",
                (source_id,),
            ).fetchall()
            return [_document_from_row(row) for row in rows]

    def delete_document(self, source_id: str, path: str) -> DocumentRecord | None:
        """Remove a deleted document and clean up any unreferenced chunks and vectors."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = self._document(db, source_id, path)
            if current is None:
                return None
            db.execute("DELETE FROM documents WHERE document_id = ?", (current.document_id,))
            self._remove_unreferenced_artifact(db, current.artifact.artifact_id)
            return current

    def record_sync_status(
        self,
        source_id: str,
        *,
        status: str,
        started_at: str,
        completed_at: str | None = None,
        indexed_count: int = 0,
        unchanged_count: int = 0,
        deleted_count: int = 0,
        failed_count: int = 0,
        last_error: str | None = None,
    ) -> None:
        success_at = completed_at if status == "completed" else None
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """INSERT INTO source_sync_status (
                       source_id, status, started_at, completed_at, last_success_at,
                       indexed_count, unchanged_count, deleted_count, failed_count, last_error
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(source_id) DO UPDATE SET
                       status = excluded.status,
                       started_at = excluded.started_at,
                       completed_at = excluded.completed_at,
                       last_success_at = COALESCE(excluded.last_success_at, source_sync_status.last_success_at),
                       indexed_count = excluded.indexed_count,
                       unchanged_count = excluded.unchanged_count,
                       deleted_count = excluded.deleted_count,
                       failed_count = excluded.failed_count,
                       last_error = excluded.last_error""",
                (
                    source_id, status, started_at, completed_at, success_at,
                    indexed_count, unchanged_count, deleted_count, failed_count, last_error,
                ),
            )

    def get_sync_status(self, source_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM source_sync_status WHERE source_id = ?", (source_id,)).fetchone()
        return dict(row) if row is not None else None

    def chunks_for(self, document_id: str, *, principals: Sequence[str]) -> list[IndexedChunk]:
        """Read a document's current chunks for trusted, resolved principals."""
        with self._connect() as db:
            rows = db.execute("""
                SELECT d.*, a.content_hash, a.embedding_revision, c.chunk_id, c.text, c.page_number, c.section
                FROM documents d JOIN artifacts a USING (artifact_id) JOIN document_chunks c USING (artifact_id)
                WHERE d.document_id = ? AND EXISTS (
                    SELECT 1 FROM json_each(d.permissions) WHERE value IN (SELECT value FROM json_each(?))
                )
                ORDER BY c.ordinal
            """, (document_id, json.dumps(list(principals))))
            return [
                IndexedChunk(_document_from_row(row), row["chunk_id"], TextBlock(row["text"], row["page_number"], row["section"]))
                for row in rows
            ]

    def search_candidates(
        self, *, vector: Sequence[float], keywords: str, embedding_revision: str,
        principals: Sequence[str], filters: DocumentFilters, limit: int,
    ) -> list[SearchCandidate]:
        """Search only authorized rows and resolve duplicate aliases within the same snapshot."""
        if not principals:
            return []
        where = [
            "a.embedding_revision = ?",
            "EXISTS (SELECT 1 FROM json_each(d.permissions) WHERE value IN (SELECT value FROM json_each(?)))",
        ]
        params: list[str | int] = [embedding_revision, json.dumps(list(principals))]
        for column, value in (
            ("d.source_id", filters.source_id), ("d.document_id", filters.document_id),
            ("d.relative_path", filters.relative_path), ("c.page_number", filters.page_number),
            ("c.section", filters.section), ("d.version", filters.document_version),
        ):
            if value is not None:
                where.append(f"{column} = ?")
                params.append(value)
        # A shared artifact can have several document IDs. Pick an authorized alias per chunk.
        eligible = f"""
            WITH eligible AS MATERIALIZED (
                SELECT c.id, MIN(d.document_id) AS document_id
                FROM documents d JOIN artifacts a USING (artifact_id) JOIN document_chunks c USING (artifact_id)
                WHERE {" AND ".join(where)}
                GROUP BY c.id
            )
        """
        with self._connect(read_only=True) as db:
            db.execute("BEGIN")
            size = db.execute("SELECT dimensions FROM vector_config WHERE singleton = 1").fetchone()
            if size is None:
                return []
            if len(vector) != size[0] or not all(math.isfinite(value) for value in vector) or not any(vector):
                raise ValueError("Query embedding is invalid for this index.")
            dense = db.execute(eligible + """
                SELECT rowid, distance FROM document_vectors
                WHERE embedding MATCH ? AND k = ? AND rowid IN (SELECT id FROM eligible)
                ORDER BY distance
            """, (*params, sqlite_vec.serialize_float32(vector), limit)).fetchall()
            lexical = db.execute(eligible + """
                SELECT document_keywords.rowid
                FROM document_keywords JOIN eligible e ON e.id = document_keywords.rowid
                WHERE document_keywords MATCH ?
                ORDER BY bm25(document_keywords, 1.0, 2.0), document_keywords.rowid
                LIMIT ?
            """, (*params, keywords, limit)).fetchall() if keywords else []

            cosine = {row["rowid"]: max(-1.0, min(1.0, 1.0 - row["distance"])) for row in dense}
            dense_ranks = {row["rowid"]: rank for rank, row in enumerate(dense, 1)}
            keyword_ranks = {row["rowid"]: rank for rank, row in enumerate(lexical, 1)}
            ids = list(dense_ranks.keys() | keyword_ranks.keys())
            if not ids:
                return []
            rows = db.execute(eligible + """
                SELECT d.*, a.content_hash, a.embedding_revision, c.id, c.chunk_id, c.text, c.page_number, c.section
                FROM eligible e JOIN documents d USING (document_id) JOIN artifacts a USING (artifact_id)
                JOIN document_chunks c ON c.id = e.id
                WHERE c.id IN (SELECT value FROM json_each(?))
            """, (*params, json.dumps(ids))).fetchall()
        return [
            SearchCandidate(
                IndexedChunk(_document_from_row(row), row["chunk_id"], TextBlock(row["text"], row["page_number"], row["section"])),
                cosine.get(row["id"]), dense_ranks.get(row["id"]), keyword_ranks.get(row["id"]),
            )
            for row in rows
        ]
