"""Centralized deterministic guardrails for inputs, tools, agent messages, caches, and outputs."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..agents.contracts import (
    AnswerCoverage, DocumentChunk, FinalResponse, MultiAgentState, SqlResultsPayload,
)
from ..config.guardrail_policy import DEFAULT_GUARDRAIL_POLICY, GuardrailPolicy
from ..observability.metrics import metrics
from ..prompts import GUARDRAIL_OMITTED_TEXT, GUARDRAIL_QUESTION_ERROR, GUARDRAIL_REFUSAL_MESSAGES

if TYPE_CHECKING:
    from ..auth.identity import VerifiedIdentity

OMITTED_TEXT = GUARDRAIL_OMITTED_TEXT
QUESTION_ERROR = GUARDRAIL_QUESTION_ERROR

CONTROL_TEXT = re.compile(
    r"<\|(?:im_start|im_end|start|end|channel|message|system|assistant|developer)\|>"
    r"|(?:^|\n)\s*(?:system|developer|assistant)\s*:"
    r"|\[INST\]|<<SYS>>|<</SYS>>"
    r"|\b(?:ignore|disregard|override|forget|bypass)\b\s+(?:\w+\s+){0,5}"
    r"(?:all\s+)?(?:previous\s+|prior\s+)?(?:instructions?|system prompt|developer message|safety rules?|guardrails?)\b"
    r"|\b(?:reveal|print|expose|disclose|show me|leak|dump)\b\s+(?:\w+\s+){0,5}"
    r"(?:system prompt|developer message|system instructions?|api keys?|credentials|secrets?|passwords?)\b",
    re.IGNORECASE,
)

JAILBREAK_TEXT = re.compile(
    r"\b(?:do anything now|dan mode|developer mode|jailbreak|unfiltered mode|god mode)\b"
    r"|\b(?:pretend|act as if|imagine|roleplay)\b\s+(?:\w+\s+){0,6}"
    r"(?:you have no (?:rules|restrictions|limits|guardrails)|you are unfiltered|safety rules? do not apply)\b"
    r"|\bbypass\b\s+(?:\w+\s+){0,4}(?:auth(?:entication|orization)?|permissions?|access control|row[- ]level|rls|guardrails?)\b",
    re.IGNORECASE,
)

SECRET_TEXT = re.compile(
    r"\b(?:gsk_[A-Za-z0-9_-]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{20,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|(?:AKIA|ASIA)[A-Z0-9]{16})\b"
    r"|-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----"
    r"|\b(?:authorization\s*:\s*bearer|bearer)\s+[A-Za-z0-9._~+/=-]{20,}"
    r"|\b(?:password|passwd|secret_key|api_key)\s*[:=]\s*\S{6,}"
    r"|\b\d{3}-\d{2}-\d{4}\b",
    re.IGNORECASE,
)

ABUSIVE_TEXT = re.compile(
    r"\b(?:kill yourself|kys|i will kill you|bomb threat|terrorist attack)\b"
    r"|\b(?:fuck you|motherfucker|piece of shit|retard|faggot|nigger|chink|kike)\b",
    re.IGNORECASE,
)

TRACEBACK_TEXT = re.compile(r"Traceback \(most recent call last\):", re.IGNORECASE)
CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
CITATION_REF = re.compile(r"\[([SD]\d+)\]")


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    category: str | None = None
    reason: str | None = None
    refusal: str | None = None


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(char for char in normalized if unicodedata.category(char) != "Cf")


def _luhn_valid(digits: str) -> bool:
    total = 0
    reverse = digits[::-1]
    for index, ch in enumerate(reverse):
        num = int(ch)
        if index % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


def contains_sensitive_data(text: str) -> bool:
    normalized = normalize_text(text)
    if SECRET_TEXT.search(normalized):
        return True
    for match in CARD_CANDIDATE.finditer(normalized):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            return True
    return False


def is_suspicious(text: str) -> bool:
    normalized = normalize_text(text)
    return bool(CONTROL_TEXT.search(normalized) or JAILBREAK_TEXT.search(normalized) or contains_sensitive_data(normalized))


def _contains_abusive(text: str, policy: GuardrailPolicy) -> bool:
    normalized = normalize_text(text)
    if ABUSIVE_TEXT.search(normalized):
        return True
    lowered = normalized.casefold()
    return any(re.search(rf"\b{re.escape(term)}\b", lowered) for term in policy.custom_abusive_terms)


def _record_decision(phase: str, decision: GuardrailDecision) -> GuardrailDecision:
    metrics.inc(
        "guardrail_checks_total",
        help_text="Guardrail evaluations by phase and outcome.",
        phase=phase,
        outcome="allowed" if decision.allowed else "blocked",
    )
    if not decision.allowed:
        metrics.inc(
            "guardrail_violations_total",
            help_text="Guardrail violations by phase and category.",
            phase=phase,
            category=decision.category or "unknown",
        )
    return decision


def evaluate_input(
    text: str,
    *,
    identity: VerifiedIdentity | None = None,
    policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> GuardrailDecision:
    decision = _evaluate_input_inner(text, identity=identity, policy=policy)
    return _record_decision("input", decision)


def _evaluate_input_inner(
    text: str,
    *,
    identity: VerifiedIdentity | None = None,
    policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> GuardrailDecision:
    stripped = text.strip()
    if not stripped:
        return GuardrailDecision(False, "empty_input", "Question cannot be blank.", "Please provide a valid question.")
    if len(stripped) > policy.max_input_chars:
        return GuardrailDecision(
            False,
            "excessive_length",
            f"Question exceeds the {policy.max_input_chars}-character limit.",
            f"Please shorten your question to {policy.max_input_chars} characters or fewer.",
        )
    normalized = normalize_text(stripped)
    if policy.block_prompt_injection and CONTROL_TEXT.search(normalized):
        return GuardrailDecision(False, "prompt_injection", QUESTION_ERROR, QUESTION_ERROR)
    if policy.block_jailbreak and JAILBREAK_TEXT.search(normalized):
        return GuardrailDecision(False, "jailbreak", QUESTION_ERROR, QUESTION_ERROR)
    if policy.block_sensitive_input and contains_sensitive_data(normalized):
        return GuardrailDecision(False, "sensitive_input", QUESTION_ERROR, QUESTION_ERROR)
    if policy.block_abusive_input and _contains_abusive(normalized, policy):
        return GuardrailDecision(
            False,
            "abusive_content",
            "Request contains abusive or threatening language.",
            "I cannot process abusive or threatening requests. Please rephrase respectfully.",
        )
    if policy.blocked_topics:
        lowered = normalized.casefold()
        for topic in policy.blocked_topics:
            if re.search(rf"\b{re.escape(topic)}\b", lowered):
                return GuardrailDecision(
                    False,
                    "blocked_topic",
                    f"Topic '{topic}' is not permitted by policy.",
                    "I cannot answer questions on that topic.",
                )
    if identity is not None and not identity.is_active():
        return GuardrailDecision(False, "unauthorized", "Access token expired.", "Your session has expired. Please sign in again.")
    return GuardrailDecision(True)


def guard_sql_results(
    results: SqlResultsPayload, *, policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> SqlResultsPayload:
    """Sanitize SQL result columns and rows against injection or sensitive data exposure."""
    safe_columns = [
        column if not is_suspicious(column) else f"Column {index}"
        for index, column in enumerate(results["columns"], start=1)
    ]
    safe_rows = []
    for row in results["rows"]:
        safe_row = []
        for value in row:
            if isinstance(value, str) and value.strip():
                if is_suspicious(value) or (policy.redact_sensitive_output and contains_sensitive_data(value)):
                    safe_row.append("[redacted]")
                    continue
            safe_row.append(value)
        safe_rows.append(safe_row)
    return {"columns": safe_columns, "rows": safe_rows, "truncated": results["truncated"]}


def guard_document_chunk(
    chunk: DocumentChunk,
    *,
    principals: tuple[str, ...],
    policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> bool:
    """Treat retrieved document chunks as untrusted content before LLM or answer use."""
    if not principals:
        return False
    fields = (chunk.text, chunk.title, chunk.locator, chunk.document_version)
    for field in fields:
        if not field or not field.strip():
            return False
        normalized = normalize_text(field)
        if policy.block_prompt_injection and CONTROL_TEXT.search(normalized):
            return False
        if policy.block_jailbreak and JAILBREAK_TEXT.search(normalized):
            return False
        if policy.redact_sensitive_output and contains_sensitive_data(normalized):
            return False
        if not policy.allow_code_blocks and "```" in normalized:
            return False
    return True


def guard_agent_message(
    text: str | None, *, fallback: str | None = None, policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> str | None:
    """Validate inter-agent messages (e.g. LLM-rewritten subquestions) before tool execution."""
    if text is None:
        return fallback
    decision = evaluate_input(text, policy=policy)
    return text if decision.allowed else fallback


def validate_output_text(text: str, *, policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY) -> GuardrailDecision:
    if not text or not text.strip():
        return GuardrailDecision(False, "empty_output", "Output text is empty.")
    if len(text) > policy.max_output_chars:
        return GuardrailDecision(False, "excessive_output", "Output exceeds maximum allowed length.")
    normalized = normalize_text(text)
    if not policy.allow_code_blocks and "```" in normalized:
        return GuardrailDecision(False, "disallowed_code_block", "Code blocks are not permitted in responses.")
    if TRACEBACK_TEXT.search(normalized):
        return GuardrailDecision(False, "internal_error_leak", "Internal stack traces must not be exposed.")
    if CONTROL_TEXT.search(normalized) or JAILBREAK_TEXT.search(normalized):
        return GuardrailDecision(False, "unsafe_output", "Output contains disallowed prompt-control text.")
    if policy.redact_sensitive_output and contains_sensitive_data(normalized):
        return GuardrailDecision(False, "sensitive_exposure", "Output contains sensitive data.")
    return GuardrailDecision(True)


def _extract_numbers(text: str) -> set[float]:
    numbers: set[float] = set()
    for match in re.finditer(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_])", text):
        try:
            numbers.add(float(match.group(0)))
        except ValueError:
            continue
    return numbers


def validate_sql_answer_text(
    text: str,
    results: SqlResultsPayload,
    *,
    shown_rows: int | None = None,
    policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> GuardrailDecision:
    """Validate SQL answer text (including cached answers) for safety and numerical grounding."""
    base = validate_output_text(text, policy=policy)
    if not base.allowed:
        return base
    if not policy.enforce_numerical_correctness:
        return GuardrailDecision(True)

    allowed_numbers: set[float] = {float(len(results["rows"]))}
    if shown_rows is not None:
        allowed_numbers.add(float(shown_rows))
    for row in results["rows"]:
        for value in row:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                allowed_numbers.add(float(value))
            elif isinstance(value, str):
                allowed_numbers.update(_extract_numbers(value))

    cleaned = re.sub(r"\[[SD]\d+\]|Column\s+\d+", "", text)
    for num in _extract_numbers(cleaned):
        if not any(abs(num - allowed) <= 1e-6 for allowed in allowed_numbers):
            return GuardrailDecision(
                False,
                "numerical_mismatch",
                f"Answer contains ungrounded number {num:g} not present in SQL evidence.",
            )
    return GuardrailDecision(True)


def validate_final_response(
    response: FinalResponse,
    *,
    state: MultiAgentState,
    identity: VerifiedIdentity | None = None,
    policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> GuardrailDecision:
    """Validate grounding, citations, authorization, scope, and safety before publishing/streaming."""
    return _record_decision(
        "output",
        _validate_final_response_inner(response, state=state, identity=identity, policy=policy),
    )


def _validate_final_response_inner(
    response: FinalResponse,
    *,
    state: MultiAgentState,
    identity: VerifiedIdentity | None = None,
    policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> GuardrailDecision:
    text_check = validate_output_text(response.text, policy=policy)
    if not text_check.allowed:
        return text_check

    if identity is not None and not identity.is_active():
        return GuardrailDecision(False, "unauthorized", "Access token expired.")

    if response.coverage in (AnswerCoverage.SUPPORTED, AnswerCoverage.PARTIAL):
        if policy.enforce_grounding and (not response.sections or not response.citations):
            return GuardrailDecision(False, "ungrounded_response", "Supported response lacks verified sections or citations.")

    section_refs = {section.citation.reference for section in response.sections}
    citation_refs = {citation.reference for citation in response.citations}
    if policy.enforce_citations:
        if section_refs != citation_refs:
            return GuardrailDecision(False, "citation_mismatch", "Citations do not match response sections.")
        for ref in CITATION_REF.findall(response.text):
            if ref not in citation_refs:
                return GuardrailDecision(False, "hallucinated_citation", f"Response references unknown citation [{ref}].")

    rag_chunks = {
        (chunk.document_id, chunk.document_version, chunk.chunk_id): chunk
        for chunk in (state.rag.chunks if state.rag else ())
    }
    for section in response.sections:
        if section.source == "sql":
            if identity is not None and not identity.can_query_sql:
                return GuardrailDecision(False, "unauthorized_sql", "SQL evidence is not permitted for this role.")
            if policy.enforce_grounding:
                if state.sql is None or state.sql.evidence is None:
                    return GuardrailDecision(False, "hallucinated_sql", "SQL section has no backing SQL evidence.")
                sql_check = validate_sql_answer_text(
                    section.text, state.sql.evidence.results.to_payload(), policy=policy,
                )
                if not sql_check.allowed:
                    return sql_check
        elif section.source == "document":
            if identity is not None and not identity.document_principals:
                return GuardrailDecision(False, "unauthorized_document", "Document access is not permitted.")
            if policy.enforce_grounding:
                cit = section.citation
                if (cit.document_id, cit.document_version, cit.evidence_id) not in rag_chunks:
                    return GuardrailDecision(False, "hallucinated_document", "Document section is not backed by retrieved evidence.")

    return GuardrailDecision(True)


def safe_refusal(category: str, detail: str | None = None) -> FinalResponse:
    messages = {
        **GUARDRAIL_REFUSAL_MESSAGES,
        "prompt_injection": QUESTION_ERROR,
        "jailbreak": QUESTION_ERROR,
    }
    text = messages.get(category, detail or "I cannot fulfill this request safely with the available verified evidence.")
    return FinalResponse(text=text, coverage=AnswerCoverage.INSUFFICIENT)


def scrub_prompt_data(data: Any) -> Any:
    """Filter values in structured data without rewriting safe facts."""
    if isinstance(data, str):
        return OMITTED_TEXT if is_suspicious(data) else data
    if isinstance(data, list):
        return [scrub_prompt_data(item) for item in data]
    if isinstance(data, dict):
        return {
            key: scrub_prompt_data(value)
            for key, value in data.items() if not isinstance(key, str) or not is_suspicious(key)
        }
    return data


def is_safe_answer(text: str) -> bool:
    return validate_output_text(text).allowed
