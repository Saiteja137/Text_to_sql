"""Match recent and saved conversation turns using their questions."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from collections.abc import Callable, Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..storage.conversations import save_conversation_summary
from ..storage.memory import MemoryTurn, recent_turns, saved_turns
from ..storage.query_cache import normalize_question
from ..validation.prompt_safety import is_suspicious
from ..retrieval.semantic import SemanticRetriever
from .question_intent import reusable_question_intent

MAX_EXAMPLES = 3
KEYWORD_STOP_WORDS = frozenset({
    "a", "an", "the", "and", "for", "with", "what", "show", "from", "many",
    "how", "is", "are", "give", "please", "list", "me", "of", "in", "to",
    "by", "per", "which", "does", "did", "do", "can", "could", "would", "you",
})
CONTEXT_REFERENCE = re.compile(
    r"^(?:and|also|what about)\b|\b(?:it|its|they|them|their|he|she|him|her|his|my|our|this|that|those|these|same|other|remaining|previous|earlier|above|again|instead|more)\b",
    re.IGNORECASE,
)
YEAR_FOLLOW_UP = re.compile(r"(?:(?:for|in|during|before|after)\s+)?(?:19|20)\d{2}\s*[?.!]?", re.IGNORECASE)


@dataclass(frozen=True)
class MemoryContext:
    history: str
    examples: str
    mode: str
    repeated_question: bool
    recent_seconds: float = 0
    retrieval_seconds: float = 0
    summary: str = ""


def needs_conversation_context(question: str) -> bool:
    return bool(CONTEXT_REFERENCE.search(question) or YEAR_FOLLOW_UP.fullmatch(question.strip()))


def _terms(question: str) -> set[str]:
    words = re.findall(r"[^\W_]+", question.casefold())
    return {
        word.removesuffix("s") if len(word) > 3 and not word.endswith("ss") else word
        for word in words if word not in KEYWORD_STOP_WORDS
    }


def _trigrams(terms: set[str]) -> set[str]:
    return {word[index:index + 3] for word in terms for index in range(len(word) - 2)}


def _overlap(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _similarity(terms: set[str], trigrams: set[str], candidate: set[str]) -> float:
    words = _overlap(terms, candidate)
    spelling = _overlap(trigrams, _trigrams(candidate))
    return 0.65 * words + 0.35 * spelling


def match_cached_question(question: str, candidates: Iterable[str]) -> tuple[str, list[str], bool]:
    """Rank candidate context with keyword and character overlap."""
    terms = _terms(question)
    key, intent = normalize_question(question), reusable_question_intent(question)
    trigrams = _trigrams(terms)
    closest, shared, best = "", set(), 0.20
    for candidate in candidates:
        if is_suspicious(candidate):
            continue
        if normalize_question(candidate) == key or (intent is not None and reusable_question_intent(candidate) == intent):
            return candidate, [], True
        candidate_terms = _terms(candidate)
        score = _similarity(terms, trigrams, candidate_terms)
        if score > best:
            closest, shared, best = candidate, terms & candidate_terms, score
    return closest, sorted(shared), False


def retrieve_memory(
    path: Path, workspace_id: str, session_id: str, run_id: str, question: str,
    *, max_tokens: int, count_tokens: Callable[[str], int], cached_question: str = "",
    semantic: SemanticRetriever | None = None, retention_seconds: int = 0,
) -> MemoryContext:
    started = time.perf_counter()
    key = normalize_question(question)
    intent = reusable_question_intent(question)
    terms = _terms(question)
    trigrams = _trigrams(terms)
    needs_anchor = needs_conversation_context(question)
    repeated = False
    with closing(recent_turns(path, workspace_id, session_id, run_id, retention_seconds=retention_seconds)) as recent:
        recent_candidates = [turn for turn in recent if _safe_turn(turn)]
    recent_loaded = time.perf_counter()
    saved = [turn for turn in saved_turns(path, workspace_id, run_id, retention_seconds=retention_seconds) if _safe_turn(turn)]
    semantic_scores = {
        item.question: item.score for item in semantic.rank(
            question, [turn.question for turn in [*recent_candidates, *saved]],
        )
    } if semantic else {}
    ranked_at = time.perf_counter()

    def relevance(turn: MemoryTurn) -> float:
        return max(semantic_scores.get(turn.question, 0.0), _similarity(terms, trigrams, _terms(turn.question)))

    def matches(turn: MemoryTurn) -> bool:
        return normalize_question(turn.question) == key or (intent is not None and reusable_question_intent(turn.question) == intent)

    def relevant_recent(turns: Iterable[MemoryTurn]) -> Iterable[MemoryTurn]:
        nonlocal repeated
        anchor = needs_anchor
        for turn in turns:
            if matches(turn):
                repeated = True
                continue
            if not _safe_turn(turn):
                continue
            if anchor or relevance(turn) >= 0.20:
                yield turn
                anchor = False

    history = _fit_memory(relevant_recent(recent_candidates), max_tokens, count_tokens, oldest_first=True)
    history_finished = time.perf_counter()
    recent_seconds = (recent_loaded - started) + (history_finished - ranked_at)
    selected = json.loads(history or "[]")
    previous = {normalize_question(item["question"]) for item in selected} | {key}
    if cached_question:
        previous.add(normalize_question(cached_question))
    previous_sql = {item["sql"] for item in selected if item["sql"]}
    repeated = repeated or any(matches(turn) for turn in saved)
    scored = [
        (relevance(turn), turn)
        for turn in saved if not matches(turn)
    ]
    ranked = (turn for score, turn in sorted(scored, key=lambda item: -item[0]) if score >= 0.20)
    distinct = []
    for turn in ranked:
        normalized = normalize_question(turn.question)
        sql = _sql_excerpt(turn.sql)
        if normalized not in previous and sql not in previous_sql:
            distinct.append(turn)
            previous.add(normalized)
            if sql:
                previous_sql.add(sql)
            if len(distinct) == MAX_EXAMPLES:
                break
    summary = ""
    if len(recent_candidates) > len(selected):
        included = {normalize_question(item["question"]) for item in selected}
        older = [turn for turn in recent_candidates if normalize_question(turn.question) not in included]
        candidate_summary = summarize_turns(older)
        if candidate_summary and count_tokens(history) + count_tokens(candidate_summary) <= max_tokens:
            summary = candidate_summary
            try:
                save_conversation_summary(path, workspace_id, session_id, summary, len(older))
            except sqlite3.Error:
                pass
    examples = _fit_memory(distinct, max_tokens - count_tokens(history) - count_tokens(summary), count_tokens)
    mode = ("semantic_hybrid" if semantic else "lexical") if history or examples or summary else "match" if repeated else "none"
    return MemoryContext(
        history, examples, mode, repeated, recent_seconds,
        (ranked_at - recent_loaded) + (time.perf_counter() - history_finished),
        summary=summary,
    )


def summarize_turns(turns: Iterable[MemoryTurn], *, max_chars: int = 600) -> str:
    """Summarize earlier session turns for reference resolution without treating old results as live data."""
    items = []
    for turn in turns:
        if not _safe_turn(turn):
            continue
        source = "SQL" if turn.sql else "documents"
        items.append(f"- {turn.question} (via {source})")
    if not items:
        return ""
    header = "Earlier conversation topics (historical reference only; re-query live sources for current data):\n"
    text = header + "\n".join(items[:8])
    return text[:max_chars]


def _sql_excerpt(sql: str | None) -> str | None:
    return sql[:1500] if sql else None


def _safe_turn(turn: MemoryTurn) -> bool:
    return (
        not is_suspicious(turn.question)
        and not (turn.sql and is_suspicious(turn.sql))
        and not (turn.answer_summary and is_suspicious(turn.answer_summary))
    )


def _fit_memory(
    turns: Iterable[MemoryTurn], budget: int, count_tokens: Callable[[str], int],
    *, oldest_first: bool = False,
) -> str:
    entries = []
    seen_questions: set[str] = set()
    seen_sql: set[str] = set()
    for turn in turns:
        normalized = normalize_question(turn.question)
        sql = _sql_excerpt(turn.sql)
        if normalized in seen_questions or (sql is not None and sql in seen_sql):
            continue
        payload: dict[str, Any] = {"question": turn.question, "sql": sql}
        if sql is None and turn.answer_summary:
            payload["answer_summary"] = turn.answer_summary
            payload["reference_only"] = True
        entry = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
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
