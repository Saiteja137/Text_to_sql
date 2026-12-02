"""Rank saved turns using keywords and local semantic similarity."""

from __future__ import annotations

import json
import logging
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from ..agents.embeddings import EMBEDDING_MODEL, MemoryEmbedder, get_memory_embedder
from ..storage.memory import MemoryCandidate, MemoryTurn, load_memory_candidates, recent_turns, save_embeddings
from ..validation.prompt_safety import is_suspicious
from .question_intent import count_intent

logger = logging.getLogger(__name__)
MAX_EXAMPLES = 3
MAX_EMBEDDINGS_PER_REQUEST = 64
KEYWORD_STOP_WORDS = frozenset({
    "a", "an", "the", "and", "for", "with", "what", "show", "from", "many",
    "how", "is", "are", "give", "please", "list", "me", "of", "in", "to",
})
CONTEXT_REFERENCE = re.compile(
    r"^(?:and|also|what about)\b|\b(?:it|they|them|this|that|those|these|same|previous|earlier|above|again|instead|more)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MemoryContext:
    history: str
    examples: str
    mode: str
    repeated_question: bool
    equivalent_questions: tuple[str, ...] = ()


def _normalize(question: str) -> str:
    return " ".join(question.casefold().split())


def _terms(question: str) -> set[str]:
    words = re.findall(r"[^\W_]+", question.casefold())
    return {
        word.removesuffix("s") if len(word) > 3 and not word.endswith("ss") else word
        for word in words if word not in KEYWORD_STOP_WORDS
    }


def _keyword_score(terms: set[str], question: str) -> float:
    other = _terms(question)
    union = terms | other
    return len(terms & other) / len(union) if union else 0.0


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return 0.0
    norm = math.hypot(*left) * math.hypot(*right)
    return sum(a * b for a, b in zip(left, right)) / norm if norm else 0.0


def rank_examples(
    question: str, candidates: list[MemoryCandidate], vectors: dict[int, Sequence[float]],
    query_vector: Sequence[float] | None,
) -> list[MemoryTurn]:
    """Fuse independent rankings, prioritizing an exact previous question."""
    terms = _terms(question)
    exact = _normalize(question)
    lexical = []
    semantic = []
    for candidate in candidates:
        normalized = _normalize(candidate.turn.question)
        keyword_score = _keyword_score(terms, candidate.turn.question)
        if normalized == exact or keyword_score >= 0.20:
            lexical.append((1.0 if normalized == exact else keyword_score, candidate.turn_id))
        vector = vectors.get(candidate.turn_id)
        if query_vector is not None and vector is not None:
            similarity = _cosine(query_vector, vector)
            if similarity >= 0.70:
                semantic.append((similarity, candidate.turn_id))

    scores: dict[int, float] = defaultdict(float)
    for ranking in (lexical, semantic):
        for place, (_, turn_id) in enumerate(sorted(ranking, reverse=True), start=1):
            scores[turn_id] += 1 / (10 + place)
    by_id = {candidate.turn_id: candidate.turn for candidate in candidates}
    return [
        by_id[turn_id] for turn_id in sorted(
            scores, key=lambda key: (_normalize(by_id[key].question) == exact, scores[key], key),
            reverse=True,
        )
    ]


def _semantic_vectors(
    path: Path, embedder: MemoryEmbedder, question: str, candidates: list[MemoryCandidate],
) -> tuple[Sequence[float] | None, dict[int, Sequence[float]]]:
    vectors: dict[int, Sequence[float]] = {
        item.turn_id: item.embedding for item in candidates if item.embedding is not None
    }
    missing = [item for item in candidates if item.embedding is None][:MAX_EMBEDDINGS_PER_REQUEST]
    try:
        query = embedder.query(question)
        generated = embedder.passages([item.turn.question for item in missing]) if missing else []
    except Exception as exc:
        logger.warning("Semantic memory inference failed; using keyword retrieval: %s", exc)
        return None, {}
    new_vectors = {item.turn_id: vector for item, vector in zip(missing, generated)}
    if new_vectors:
        save_embeddings(path, EMBEDDING_MODEL, new_vectors)
        vectors.update(new_vectors)
    return query, vectors


def retrieve_memory(
    path: Path, workspace_id: str, session_id: str, run_id: str, question: str,
    *, max_tokens: int, count_tokens: Callable[[str], int], semantic_enabled: bool = True,
) -> MemoryContext:
    key = _normalize(question)
    intent = count_intent(question)
    terms = _terms(question)
    needs_anchor = bool(CONTEXT_REFERENCE.search(question))
    repeated = False

    def matches(turn: MemoryTurn) -> bool:
        return _normalize(turn.question) == key or (intent is not None and count_intent(turn.question) == intent)

    def relevant_recent(turns: Iterable[MemoryTurn]) -> Iterable[MemoryTurn]:
        nonlocal repeated
        anchor = needs_anchor
        for turn in turns:
            if matches(turn):
                repeated = True
                continue
            if not _safe_turn(turn):
                continue
            if anchor or _keyword_score(terms, turn.question) >= 0.20:
                yield turn
                anchor = False

    recent_args = (path, workspace_id, session_id, run_id)
    with closing(recent_turns(*recent_args)) as recent:
        history = _fit_memory(relevant_recent(recent), max_tokens, count_tokens, oldest_first=True)
    selected = json.loads(history or "[]")
    previous = {_normalize(item["question"]) for item in selected} | {key}
    previous_sql = {item["sql"] for item in selected if item["sql"]}
    saved = [
        item for item in load_memory_candidates(path, workspace_id, run_id, EMBEDDING_MODEL)
        if _safe_turn(item.turn)
    ]
    equivalent = tuple(dict.fromkeys(item.turn.question for item in saved if matches(item.turn)))
    repeated = repeated or bool(equivalent)
    candidates = [
        item for item in saved
        if not matches(item.turn)
        and _normalize(item.turn.question) not in previous and _sql_excerpt(item.turn.sql) not in previous_sql
    ]
    if not candidates:
        mode = "recent" if history else "match" if repeated else "none"
        return MemoryContext(history, "", mode, repeated, equivalent)

    embedder = get_memory_embedder(path.parent / "embedding_models") if semantic_enabled else None
    query_vector, vectors = _semantic_vectors(path, embedder, question, candidates) if embedder else (None, {})
    mode = "hybrid" if query_vector is not None and vectors else "keyword"
    ranked = rank_examples(question, candidates, vectors, query_vector)
    distinct = []
    for turn in ranked:
        normalized = _normalize(turn.question)
        sql = _sql_excerpt(turn.sql)
        if normalized not in previous and sql not in previous_sql:
            distinct.append(turn)
            previous.add(normalized)
            if sql:
                previous_sql.add(sql)
            if len(distinct) == MAX_EXAMPLES:
                break
    examples = _fit_memory(distinct, max_tokens - count_tokens(history), count_tokens)
    return MemoryContext(history, examples, mode, repeated, equivalent)


def _sql_excerpt(sql: str | None) -> str | None:
    return sql[:1500] if sql else None


def _safe_turn(turn: MemoryTurn) -> bool:
    return not is_suspicious(turn.question) and not (turn.sql and is_suspicious(turn.sql))


def _fit_memory(
    turns: Iterable[MemoryTurn], budget: int, count_tokens: Callable[[str], int],
    *, oldest_first: bool = False,
) -> str:
    entries = []
    seen_questions: set[str] = set()
    seen_sql: set[str] = set()
    for turn in turns:
        normalized = _normalize(turn.question)
        sql = _sql_excerpt(turn.sql)
        if normalized in seen_questions or sql in seen_sql:
            continue
        entry = json.dumps({
            "question": turn.question,
            "sql": sql,
        }, ensure_ascii=False, separators=(",", ":"))
        candidate = [entry, *entries] if oldest_first else [*entries, entry]
        if count_tokens("[" + ",".join(candidate) + "]") > budget:
            if oldest_first and entries:
                break
            continue
        entries = candidate
        seen_questions.add(normalized)
        if sql:
            seen_sql.add(sql)
    return "[" + ",".join(entries) + "]" if entries else ""
