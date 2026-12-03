"""Plan which evidence sources a question requires before running an agent."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Callable
from typing import Literal

from ..agents.contracts import Route, RouteDependency, RoutingDecision
from ..agents.groq_client import GroqClientError
from ..prompts import DEFAULT_CLARIFICATION_PROMPT
from ..validation.prompt_safety import is_safe_answer, is_suspicious
from .question_intent import conversational_reply, count_intent


RouteClassifier = Callable[[str, tuple[str, ...], tuple[str, ...]], str]
DEFAULT_CLARIFICATION = DEFAULT_CLARIFICATION_PROMPT
MAX_QUESTION = 1000
FIELDS = {"route", "confidence", "sql_question", "rag_question", "dependency", "clarification"}
GREETING_PREFIX = re.compile(r"^(?:hi|hey|hello)[,!.]\s*", re.I)
DOCUMENT = re.compile(
    r"\b(?:polic(?:y|ies)|handbooks?|guidelines?|procedures?|documentation|documents?|docs|manuals?|sop"
    r"|(?:expense|travel) reimbursement|(?:annual|parental|sick) leave|vacation allowance)\b", re.I,
)
DOCUMENT_SOURCE = re.compile(
    r"\b(?:does|do)\s+(?:our |the |a )?(?:\w+\s+){0,3}(?:handbook|policy|manual|procedure|guidelines?)\s+"
    r"(?:say|state|require|recommend|specify|allow|mention)\b"
    r"|\baccording to (?:our |the )?(?:\w+\s+){0,3}(?:handbook|policy|manual|guidelines?)\b"
    r"|\b(?:which|find|search|show me) (?:the |our )?(?:company |internal )?(?:documents?|docs|handbooks?|manuals?)\b",
    re.I,
)
DATA = re.compile(
    r"\b(?:students?|employees?|staff|departments?|courses?|enrollment|enrolment|enrollments|credits|gpa"
    r"|scholarships?|academic status|headcount|database|structured records)\b", re.I,
)
DATA_OP = re.compile(
    r"\b(?:how many|count|list|show|give me|tell me|which|who|average|median|highest|lowest|most|fewest"
    r"|sum|total|number of|headcount|breakdown|rank|compare|top|bottom|ratio|percent(?:age)?|names?|enrolled)\b", re.I,
)
DEPEND_ON_DOC = re.compile(r"\b(?:meet|meets|qualif(?:y|ies)|eligible|eligibility|satisfy|comply)\b", re.I)
FOLLOW_UP = re.compile(r"^(?:and|also|what about|how about)\b|^(?:(?:for|in|during)\s+)?(?:19|20)\d{2}[?.!]?$", re.I)
INCOMPLETE = re.compile(
    r"^(?:how many|what is the total|what is that|show me|show me the data|list them|tell me more)[?.!]*$", re.I,
)
UNSUPPORTED = re.compile(
    r"^(?:(?:please|can you|could you|would you)\s+)?(?:delete|drop|truncate|insert|update|modify|add(?!\s+up\b)|remove)\b"
    r"|^(?:what(?: is|'s) (?:the )?weather\b|write (?:me )?(?:a |an )?(?:poem|story|python script)\b)", re.I,
)
SPLIT = re.compile(
    r"\s*;\s*|(?<=\?)\s+|\s+(?:and|then|and then)\s+(?=(?:what|which|who|how|list|show|please"
    r"|can you|could you|would you|delete|insert|update|drop|truncate|modify|add|remove)\b)", re.I,
)
SHARED_CONDITION = re.compile(r"^(?:for|in|from|during|as of|under|considering|given|based on|using)\b", re.I)
CROSS_REFERENCE = re.compile(r"\b(?:that|those|these|them|their|it|same|above|former|latter)\b", re.I)
NUMBERS = re.compile(r"(?<![\w])\d+(?:[.,]\d+)*(?:%)?")
QUOTED = re.compile(r'''"([^"\n]+)"|(?<!\w)'([^'\n]+)'(?!\w)''')
SQL_TEXT = re.compile(r"^\s*(?:select\b.+\bfrom\b|with\s+\w+\s+as\s*\()", re.I | re.S)
PRIVATE_INFO = re.compile(r"\b(?:password|credential|api key|social security|access token)s?\b", re.I)


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _subject_route(question: str, database_tables: tuple[str, ...]) -> Route | None:
    tokens = set(re.findall(r"[^\W_]+", question.casefold()))
    data_subject = DATA.search(question) or any(
        table.lower() in tokens
        or (table.endswith("s") and table[:-1].lower() in tokens)
        for table in database_tables
    )
    data = bool(count_intent(question) or (data_subject and DATA_OP.search(question)))
    documents = bool(DOCUMENT.search(question))
    if documents:
        if DOCUMENT_SOURCE.search(question) and not DEPEND_ON_DOC.search(question):
            return Route.RAG_ONLY
        return None if data else Route.RAG_ONLY
    return Route.SQL_ONLY if data else None


def _single(
    route: Route, question: str, *, confidence: float, method: Literal["rules", "llm"], reason: str,
) -> RoutingDecision:
    return RoutingDecision(
        route, confidence, method, reason,
        sql_question=question if route is Route.SQL_ONLY else None,
        rag_question=question if route is Route.RAG_ONLY else None,
        clarification=DEFAULT_CLARIFICATION if route is Route.CLARIFICATION else None,
    )


def _split_clauses(text: str) -> list[str]:
    quoted = [match.span() for match in QUOTED.finditer(text)]
    parts = []
    offset = 0
    for split in SPLIT.finditer(text):
        if any(start <= split.start() < end for start, end in quoted):
            continue
        parts.append(text[offset:split.start()].strip())
        offset = split.end()
    parts.append(text[offset:].strip())
    return [part for part in parts if part]


def _rules(question: str, history: tuple[str, ...], tables: tuple[str, ...]) -> RoutingDecision | None:
    if conversational_reply(question):
        return _single(Route.GENERAL, question, confidence=1, method="rules", reason="supported_conversation")
    text = GREETING_PREFIX.sub("", question.strip())
    if UNSUPPORTED.search(text):
        return _single(Route.OUT_OF_SCOPE, question, confidence=1, method="rules", reason="unsupported_request")
    parts = _split_clauses(text)
    if any(UNSUPPORTED.search(part) for part in parts[1:]):
        return _single(Route.OUT_OF_SCOPE, question, confidence=1, method="rules", reason="unsupported_request")
    sources = {_subject_route(_normalized(part), tables): part for part in parts}
    if len(sources) == 1 and (source := next(iter(sources))) is not None:
        return _single(source, question, confidence=1, method="rules", reason="explicit_source")
    if len(parts) == 2 and not (SHARED_CONDITION.match(parts[0]) or CROSS_REFERENCE.search(parts[1])):
        if sources.keys() == {Route.SQL_ONLY, Route.RAG_ONLY}:
            return RoutingDecision(
                Route.HYBRID, 1, "rules", "independent_clauses",
                sql_question=sources[Route.SQL_ONLY], rag_question=sources[Route.RAG_ONLY],
                dependency=RouteDependency.INDEPENDENT,
            )
    text = _normalized(text)
    if not text or INCOMPLETE.fullmatch(text):
        return _single(Route.CLARIFICATION, question, confidence=1, method="rules", reason="missing_details")
    if FOLLOW_UP.search(text):
        if history and FOLLOW_UP.search(text) and not DOCUMENT.search(text) and not DATA.search(text):
            topic = _subject_route(GREETING_PREFIX.sub("", history[0]), tables)
            if topic:
                return _single(topic, question, confidence=1, method="rules", reason="conversation_reference")
        if not history:
            return _single(Route.CLARIFICATION, question, confidence=1, method="rules", reason="missing_details")
    return None


def _values(text: str) -> tuple[set[str], set[str]]:
    return set(NUMBERS.findall(text)), {first or second for first, second in QUOTED.findall(text)}


def _validate_hybrid(
    sql: object, rag: object, dependency: RouteDependency, question: str, history: tuple[str, ...], tables: tuple[str, ...],
) -> tuple[str, str]:
    if not isinstance(sql, str) or not isinstance(rag, str):
        raise ValueError("Invalid hybrid subquestions")
    sql, rag = sql.strip(), rag.strip()
    for part in (sql, rag):
        if not part or len(part) > MAX_QUESTION or not is_safe_answer(part) or SQL_TEXT.search(part) or UNSUPPORTED.search(part):
            raise ValueError("Invalid hybrid subquestions")
    if _normalized(sql).casefold() == _normalized(rag).casefold():
        raise ValueError("Hybrid subquestions must ask about different sources")
    if dependency is RouteDependency.INDEPENDENT and DEPEND_ON_DOC.search(question) and DOCUMENT.search(question):
        raise ValueError("Hybrid route discarded a document prerequisite")
    original = _values(question)
    allowed = _values("\n".join((question, *history)))
    actual = _values(f"{sql}\n{rag}")
    if any(not required <= included <= permitted for required, included, permitted in zip(original, actual, allowed)):
        raise ValueError("Hybrid subquestions changed explicit filters")
    if _subject_route(sql, tables) is Route.RAG_ONLY or _subject_route(rag, tables) is Route.SQL_ONLY:
        raise ValueError("Hybrid subquestions were assigned to the wrong evidence sources")
    prefix, separator, _ = question.partition(",")
    if separator and SHARED_CONDITION.match(prefix):
        for part in (sql, rag):
            if any(not required <= included for required, included in zip(_values(prefix), _values(part))):
                raise ValueError("Hybrid subquestions dropped a shared condition")
    return sql, rag


def _validate_model(raw: str, question: str, history: tuple[str, ...], tables: tuple[str, ...]) -> RoutingDecision:
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.keys() != FIELDS:
        raise ValueError("Invalid routing object")
    route = Route(payload["route"])
    confidence = payload["confidence"]
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1 or not math.isfinite(confidence):
        raise ValueError("Invalid route confidence")
    sql, rag, dependency, clarification = (
        payload["sql_question"], payload["rag_question"], payload["dependency"], payload["clarification"],
    )
    if route is Route.HYBRID:
        dependency = RouteDependency(dependency)
        sql, rag = _validate_hybrid(sql, rag, dependency, question, history, tables)
    elif any(value is not None for value in (sql, rag, dependency)):
        raise ValueError("Only hybrid routes may contain subquestions or dependencies")
    if route is Route.CLARIFICATION:
        if (
            not isinstance(clarification, str) or len(clarification.strip()) > 240
            or not clarification.strip().endswith("?") or clarification.count("?") != 1
            or not is_safe_answer(clarification) or PRIVATE_INFO.search(clarification)
        ):
            raise ValueError("Invalid clarification question")
    elif clarification is not None:
        raise ValueError("Unexpected clarification question")
    if route is Route.HYBRID:
        return RoutingDecision(
            route, confidence, "llm", "model_classification",
            sql_question=sql, rag_question=rag, dependency=dependency,
        )
    decision = _single(route, question, confidence=confidence, method="llm", reason="model_classification")
    if route is Route.CLARIFICATION:
        return RoutingDecision(route, confidence, "llm", decision.reason, clarification=clarification.strip())
    return decision


def route_question(
    question: str, *, history: tuple[str, ...] = (), database_tables: tuple[str, ...] = (),
    classify: RouteClassifier | None = None, min_confidence: float = 0.75,
) -> RoutingDecision:
    """Return a validated plan without executing either retrieval branch."""
    if not 0 <= min_confidence <= 1:
        raise ValueError("Router confidence threshold must be between 0 and 1")
    if len(question) > MAX_QUESTION or is_suspicious(question):
        return _single(Route.OUT_OF_SCOPE, question, confidence=1, method="rules", reason="input_policy")
    history = tuple(
        text[:350] for text in history
        if text.strip() and not is_suspicious(text) and not conversational_reply(text)
        and not UNSUPPORTED.search(GREETING_PREFIX.sub("", text.strip()))
    )[:2]
    if decision := _rules(question, history, database_tables):
        return decision

    def fallback(reason: str, confidence: float | None = None) -> RoutingDecision:
        return RoutingDecision(
            Route.CLARIFICATION, confidence, "fallback", reason, clarification=DEFAULT_CLARIFICATION,
        )

    if classify is None:
        return fallback("classifier_unavailable")
    try:
        raw = classify(question, history, database_tables)
    except (GroqClientError, TimeoutError):
        return fallback("classifier_unavailable")
    try:
        decision = _validate_model(raw, question, history, database_tables)
    except (TypeError, ValueError):
        return fallback("invalid_model_output")
    if decision.confidence is None or decision.confidence < min_confidence:
        return fallback("low_confidence", decision.confidence)
    return decision
