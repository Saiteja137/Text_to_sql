"""Local sentence embeddings for semantic chat-memory search."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class MemoryEmbedder(Protocol):
    def query(self, text: str) -> list[float]: ...

    def passages(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedMemory:
    def __init__(self, cache_dir: Path) -> None:
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=EMBEDDING_MODEL, cache_dir=str(cache_dir), threads=2)

    def query(self, text: str) -> list[float]:
        return next(self.model.query_embed(text)).tolist()

    def passages(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.passage_embed(texts)]


@lru_cache(maxsize=2)
def get_memory_embedder(cache_dir: Path) -> MemoryEmbedder | None:
    try:
        return FastEmbedMemory(cache_dir)
    except Exception as exc:
        # Model downloads and optional inference libraries must not block chat retrieval.
        logger.warning("Semantic memory unavailable; using keyword retrieval: %s", exc)
        return None
