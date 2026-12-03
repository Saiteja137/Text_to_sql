"""Local document embeddings with a version derived from the model files."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Protocol

from ..models import load_embedding_model


class DocumentEmbedder(Protocol):
    @property
    def revision(self) -> str: ...

    def token_offsets(self, text: str) -> Sequence[tuple[int, int]]: ...

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


class LocalDocumentEmbedder:
    def __init__(self, model_path: Path, *, cache_size: int = 256) -> None:
        self.model_path = model_path.resolve()
        self._cache_size = max(0, cache_size)
        self._cache_lock = threading.Lock()
        self._embedding_cache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()

    @cached_property
    def revision(self) -> str:
        if not (self.model_path / "model.safetensors").is_file():
            raise ValueError("Local embedding model is missing. Run python -m src.retrieval.setup.")
        digest = hashlib.sha256()
        files = sorted(p for p in self.model_path.rglob("*") if p.is_file() and p.suffix in {
            ".json", ".safetensors", ".txt", ".model",
        })
        for path in files:
            digest.update(path.relative_to(self.model_path).as_posix().encode() + b"\0")
            file_hash = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    file_hash.update(block)
            digest.update(file_hash.digest())
        return digest.hexdigest()

    @cached_property
    def model(self):
        return load_embedding_model(str(self.model_path))

    def token_offsets(self, text: str) -> Sequence[tuple[int, int]]:
        return self.model.tokenizer(
            text, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False,
        )["offset_mapping"]

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        if not texts:
            return []
        revision = self.revision
        results: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        if self._cache_size > 0:
            with self._cache_lock:
                for idx, text in enumerate(texts):
                    cached = self._embedding_cache.get((revision, text))
                    if cached is not None:
                        self._embedding_cache.move_to_end((revision, text))
                        results[idx] = cached
                    else:
                        missing_indices.append(idx)
                        missing_texts.append(text)
        else:
            missing_indices = list(range(len(texts)))
            missing_texts = list(texts)

        if missing_texts:
            if any(len(row) > self.model.max_seq_length for row in self.model.tokenizer(
                missing_texts, add_special_tokens=True, truncation=False, verbose=False,
            )["input_ids"]):
                raise ValueError("Chunk exceeds the embedding model context. Reduce DOCUMENT_CHUNK_TOKENS.")
            encoded = self.model.encode(
                missing_texts, normalize_embeddings=True, show_progress_bar=False,
            ).tolist()
            for idx, text, vec in zip(missing_indices, missing_texts, encoded):
                results[idx] = vec
                if self._cache_size > 0:
                    with self._cache_lock:
                        key = (revision, text)
                        self._embedding_cache[key] = vec
                        self._embedding_cache.move_to_end(key)
                        while len(self._embedding_cache) > self._cache_size:
                            self._embedding_cache.popitem(last=False)
        return [vec for vec in results if vec is not None]
