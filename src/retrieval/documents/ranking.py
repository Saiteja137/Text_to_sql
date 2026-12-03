"""Normalize requests, rerank hybrid candidates, and fit intact evidence to a budget."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from ...agents.contracts import RetrievalScores
from ...storage.document_index import SearchCandidate
from .chunking import TokenOffsets


WORDS = re.compile(r"[^\W_]+", re.UNICODE)
STOP_WORDS = frozenset("""
    a an are as at be been by can could did do does for from give had has have how i
    in is it me of on or please should tell than that the their them this to was we
    were what when where which who why will with would you your and
""".split())


@dataclass(frozen=True)
class SearchQuery:
    text: str
    terms: tuple[str, ...]

    @property
    def fts_query(self) -> str:
        return " OR ".join(f'"{term}"' for term in self.terms)


def prepare_query(question: str) -> SearchQuery:
    text = " ".join(unicodedata.normalize("NFKC", question).split())
    terms = tuple(dict.fromkeys(word for word in _words(text) if word not in STOP_WORDS))
    return SearchQuery(text, terms[:24])


def _words(text: str) -> list[str]:
    return WORDS.findall(unicodedata.normalize("NFKC", text).casefold())


def _term_key(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and not word.endswith("ss"):
        return word.removesuffix("s")
    return word


@dataclass(frozen=True)
class RankedChunk:
    candidate: SearchCandidate
    scores: RetrievalScores


def rerank(
    query: SearchQuery, candidates: Sequence[SearchCandidate], *, min_cosine: float,
) -> list[RankedChunk]:
    terms = {_term_key(term) for term in query.terms}
    if not terms:
        return []
    ranked = []
    for candidate in candidates:
        block = candidate.chunk.block
        heading_terms = {_term_key(word) for word in _words(block.section or "")}
        passage_terms = {_term_key(word) for word in _words(block.text)} | heading_terms
        overlap = len(terms & passage_terms)
        coverage = overlap / len(terms)
        semantic = candidate.cosine if candidate.cosine is not None else 0.0
        dense_relevant = candidate.cosine is not None and semantic >= min_cosine
        lexical_relevant = (
            candidate.keyword_rank is not None and overlap >= min(2, len(terms)) and coverage >= 0.4
        )
        if not (dense_relevant or lexical_relevant):
            continue
        # Reciprocal ranks combine the two searches. Coverage and heading matches break near ties.
        reciprocal = sum(21 / (20 + rank) for rank in (candidate.dense_rank, candidate.keyword_rank) if rank)
        hybrid = reciprocal / 2
        heading_coverage = len(terms & heading_terms) / len(terms)
        relevance = 0.35 * hybrid + 0.30 * max(0.0, semantic) + 0.30 * coverage + 0.05 * heading_coverage
        ranked.append(RankedChunk(
            candidate, RetrievalScores(candidate.cosine, candidate.keyword_rank, hybrid, relevance),
        ))
    return sorted(ranked, key=lambda item: (-item.scores.rerank, item.candidate.chunk.chunk_id))


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[pos:pos + 4]) for pos in range(len(words) - 3)}


def fit_context(
    ranked: Sequence[RankedChunk], *, top_k: int, token_budget: int, token_offsets: TokenOffsets,
) -> tuple[list[RankedChunk], int]:
    selected: list[RankedChunk] = []
    seen_text: set[str] = set()
    shingles_by_document: dict[str, list[set[tuple[str, ...]]]] = {}
    used = 0
    for item in ranked:
        chunk = item.candidate.chunk
        text = " ".join(chunk.block.text.casefold().split())
        if text in seen_text:
            continue
        shingles = _shingles(text)
        document_shingles = shingles_by_document.get(chunk.document.document_id, [])
        if shingles and any(len(shingles & earlier) / len(shingles | earlier) >= 0.8 for earlier in document_shingles):
            continue
        tokens = len(token_offsets(chunk.block.text))
        if not tokens or used + tokens > token_budget:
            continue
        selected.append(item)
        seen_text.add(text)
        shingles_by_document.setdefault(chunk.document.document_id, []).append(shingles)
        used += tokens
        if len(selected) == top_k:
            break
    return selected, used
