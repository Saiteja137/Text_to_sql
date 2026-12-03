"""Ingest a trusted document directory into a dedicated local vector database."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path, PurePosixPath

from ...config.settings import load_settings
from ...storage.document_index import Artifact, DocumentIndex, EmbeddedChunk
from ...storage.query_cache import invalidate_cache_for_document
from .chunking import ChunkConfig, chunk_block
from .embeddings import DocumentEmbedder, LocalDocumentEmbedder
from .parsers import SUPPORTED_FORMATS, DocumentParseError, parse_document


PIPELINE_REVISION = 1


@dataclass(frozen=True)
class FileResult:
    path: str
    status: str
    document_id: str | None = None
    version: int | None = None
    error: str | None = None


def _permissions(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, str) or any(
        not isinstance(principal, str) or not principal.strip() or principal.strip() == "*"
        for principal in values
    ):
        raise ValueError("Access permissions must be explicit user or group principals.")
    return tuple(sorted({principal.strip() for principal in values}))


class DocumentIngestor:
    def __init__(
        self, index: DocumentIndex, embedder: DocumentEmbedder, *, chunks: ChunkConfig = ChunkConfig(),
        batch_size: int = 32, max_file_bytes: int = 25 * 1024 * 1024, max_chunks: int = 5000,
    ) -> None:
        if min(batch_size, max_file_bytes, max_chunks) < 1:
            raise ValueError("Ingestion batch size and file and chunk limits must be positive.")
        self.index = index
        self.embedder = embedder
        self.chunks = chunks
        self.batch_size = batch_size
        self.max_file_bytes = max_file_bytes
        self.max_chunks = max_chunks

    def sync_directory(
        self, root: Path, *, source_id: str, default_permissions: Sequence[str] = (),
        permissions_by_path: Mapping[str, Sequence[str]] | None = None,
        state_path: Path | None = None,
    ) -> list[FileResult]:
        """Synchronize additions, modifications, permission changes, and deletions with status tracking."""
        return self.ingest_directory(
            root,
            source_id=source_id,
            default_permissions=default_permissions,
            permissions_by_path=permissions_by_path,
            reconcile_deletions=True,
            state_path=state_path,
        )

    def ingest_directory(
        self, root: Path, *, source_id: str, default_permissions: Sequence[str] = (),
        permissions_by_path: Mapping[str, Sequence[str]] | None = None,
        reconcile_deletions: bool = False,
        state_path: Path | None = None,
    ) -> list[FileResult]:
        if not source_id.strip() or "\0" in source_id:
            raise ValueError("A stable source ID is required.")
        started_at = datetime.now(timezone.utc).isoformat()
        self.index.record_sync_status(source_id, status="running", started_at=started_at)
        try:
            root = root.resolve(strict=True)
            if not root.is_dir():
                raise ValueError("The document source must be a directory.")
            defaults = _permissions(default_permissions)
            overrides = {path: _permissions(values) for path, values in (permissions_by_path or {}).items()}
            paths = {
                path.relative_to(root).as_posix(): path
                for path in sorted(root.rglob("*"))
                if path.suffix.lower() in SUPPORTED_FORMATS and path.is_file()
                and not path.is_symlink() and path.resolve().is_relative_to(root)
            }
            unknown = overrides.keys() - paths.keys()
            if unknown:
                raise ValueError(f"Permission manifest references files outside this scan: {', '.join(sorted(unknown))}.")

            results = []
            for relative, path in paths.items():
                try:
                    item = self._ingest_file(source_id, relative, path, overrides.get(relative, defaults))
                    if state_path is not None and item.document_id and item.status in {
                        "indexed", "duplicate", "permissions_updated",
                    }:
                        invalidate_cache_for_document(state_path, item.document_id)
                    results.append(item)
                except Exception as exc:
                    # Isolate one corrupt document or failed embedding from the rest of the batch.
                    results.append(FileResult(relative, "failed", error=str(exc) or type(exc).__name__))

            if reconcile_deletions:
                for existing in self.index.list_documents(source_id):
                    if existing.relative_path not in paths:
                        deleted = self.index.delete_document(source_id, existing.relative_path)
                        if deleted is not None:
                            if state_path is not None:
                                invalidate_cache_for_document(state_path, deleted.document_id)
                            results.append(FileResult(
                                existing.relative_path, "deleted", deleted.document_id, deleted.version,
                            ))
        except Exception as exc:
            self.index.record_sync_status(
                source_id,
                status="failed",
                started_at=started_at,
                completed_at=datetime.now(timezone.utc).isoformat(),
                last_error=str(exc) or type(exc).__name__,
            )
            raise

        indexed = sum(item.status in {"indexed", "duplicate", "permissions_updated"} for item in results)
        unchanged = sum(item.status == "unchanged" for item in results)
        deleted_count = sum(item.status == "deleted" for item in results)
        failed = [item for item in results if item.status == "failed"]
        self.index.record_sync_status(
            source_id,
            status="partial_failure" if failed else "completed",
            started_at=started_at,
            completed_at=datetime.now(timezone.utc).isoformat(),
            indexed_count=indexed,
            unchanged_count=unchanged,
            deleted_count=deleted_count,
            failed_count=len(failed),
            last_error="; ".join(f"{item.path}: {item.error}" for item in failed[:5]) if failed else None,
        )
        return results

    def _ingest_file(self, source_id: str, relative: str, path: Path, permissions: tuple[str, ...]) -> FileResult:
        before = self.index.document(source_id, relative)
        revoked = False
        if before and set(before.permissions) - set(permissions):
            # Remove revoked grants even if reading or embedding the replacement fails.
            retained = tuple(principal for principal in before.permissions if principal in permissions)
            before, _ = self.index.publish(source_id, relative, before.artifact, retained, (), expected=before)
            revoked = True
        with path.open("rb") as stream:
            content = stream.read(self.max_file_bytes + 1)
        if len(content) > self.max_file_bytes:
            raise DocumentParseError(f"Document exceeds the {self.max_file_bytes}-byte file limit.")
        content_hash = hashlib.sha256(content).hexdigest()
        suffix = path.suffix.lower()
        if suffix == ".markdown":
            suffix = ".md"
        revision = self.embedder.revision
        artifact_id = hashlib.sha256(json.dumps([
            suffix, content_hash, revision, self.chunks.tokens, self.chunks.overlap, PIPELINE_REVISION,
        ]).encode()).hexdigest()
        artifact = Artifact(artifact_id, content_hash, revision)
        if before and before.artifact == artifact and before.permissions == permissions:
            return FileResult(relative, "permissions_updated" if revoked else "unchanged", before.document_id, before.version)
        embedded = () if self.index.has_artifact(artifact_id) else self._embed_document(content, suffix)
        document, status = self.index.publish(source_id, relative, artifact, permissions, embedded, expected=before)
        return FileResult(relative, status, document.document_id, document.version)

    def _embed_document(self, content: bytes, suffix: str) -> tuple[EmbeddedChunk, ...]:
        chunks = (
            chunk
            for block in parse_document(content, suffix)
            for chunk in chunk_block(block, self.chunks, self.embedder.token_offsets)
        )
        blocks = list(islice(chunks, self.max_chunks + 1))
        if len(blocks) > self.max_chunks:
            raise DocumentParseError(f"Document exceeds the {self.max_chunks}-chunk limit.")
        if not blocks:
            raise DocumentParseError("The embedding tokenizer found no usable text.")
        result = []
        for start in range(0, len(blocks), self.batch_size):
            batch = blocks[start:start + self.batch_size]
            vectors = self.embedder.embed([block.text for block in batch])
            if len(vectors) != len(batch):
                raise ValueError("Embedding model returned a different number of vectors than chunks.")
            result.extend(EmbeddedChunk(block, vector) for block, vector in zip(batch, vectors))
        return tuple(result)


def _read_manifest(path: Path | None) -> dict[str, list[str]]:
    if path is None:
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict) or any(
        not isinstance(name, str) or name != PurePosixPath(name).as_posix() or not isinstance(acl, list)
        for name, acl in manifest.items()
    ):
        raise ValueError("The permission manifest must map relative POSIX file paths to principal lists.")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Index PDF, DOCX, TXT, and Markdown company documents.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source-id", required=True, help="Stable name of this document collection.")
    parser.add_argument("--allow", action="append", default=[], metavar="PRINCIPAL",
                        help="Default access principal. Repeat to grant multiple principals.")
    parser.add_argument("--permissions", type=Path, help="JSON overrides keyed by source-relative file path.")
    args = parser.parse_args()

    try:
        settings = load_settings()
        index_path = Path(settings["DOCUMENT_INDEX_PATH"]).resolve()
        if index_path in {Path(settings[key]).resolve() for key in ("DATABASE_PATH", "STATE_DB_PATH")}:
            raise ValueError("DOCUMENT_INDEX_PATH must be separate from the SQL database and chat state.")
        ingestor = DocumentIngestor(
            DocumentIndex(index_path), LocalDocumentEmbedder(Path(settings["SEMANTIC_MODEL_PATH"]) / "embedding"),
            chunks=ChunkConfig(settings["DOCUMENT_CHUNK_TOKENS"], settings["DOCUMENT_CHUNK_OVERLAP"]),
            batch_size=settings["DOCUMENT_EMBED_BATCH_SIZE"],
            max_file_bytes=settings["DOCUMENT_MAX_FILE_MB"] * 1024 * 1024, max_chunks=settings["DOCUMENT_MAX_CHUNKS"],
        )
        results = ingestor.ingest_directory(
            args.directory, source_id=args.source_id, default_permissions=args.allow,
            permissions_by_path=_read_manifest(args.permissions),
        )
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps([asdict(result) for result in results], indent=2))
    return int(any(result.status == "failed" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
