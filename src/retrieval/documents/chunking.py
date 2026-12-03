"""Bounded, overlapping windows within each page or section."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from .parsers import TextBlock

TokenOffsets = Callable[[str], Sequence[tuple[int, int]]]


@dataclass(frozen=True)
class ChunkConfig:
    tokens: int = 180
    overlap: int = 30

    def __post_init__(self) -> None:
        if self.tokens <= 0 or not 0 <= self.overlap < self.tokens:
            raise ValueError("Chunk size must be positive and overlap must be smaller than the chunk size.")


def chunk_block(block: TextBlock, config: ChunkConfig, token_offsets: TokenOffsets) -> Iterator[TextBlock]:
    offsets = token_offsets(block.text)
    start = 0
    while start < len(offsets):
        end = min(start + config.tokens, len(offsets))
        text = block.text[offsets[start][0]:offsets[end - 1][1]].strip()
        if text:
            yield TextBlock(text, block.page_number, block.section)
        if end == len(offsets):
            break
        start = end - config.overlap
