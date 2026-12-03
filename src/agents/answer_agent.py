"""Generate the final answer from verified references to the current run's evidence."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from ..config.guardrail_policy import DEFAULT_GUARDRAIL_POLICY, GuardrailPolicy
from ..observability.tracking import TrackingAgent
from ..prompts import EVIDENCE_ANSWER_PROMPT
from ..storage.query_cache import (
    DEFAULT_CACHE_VERSION, answer_evidence_hash, cache_answer, get_cached_answer, question_cache_key,
)
from ..validation.guardrails import (
    guard_document_chunk, is_safe_answer, validate_sql_answer_text,
)
from .contracts import (
    AgentError, AgentStatus, AnswerCoverage, Citation, DocumentChunk, EvidenceConflict, FinalResponse,
    GroundedAnswerInput, GroundedAnswerOutput, GroundedSection, Intent, SqlEvidence, SqlResultsPayload, SqlValue,
)
from .execution_budget import check_budget, retry_fits
from .evidence_comparison import has_matching_disagreement
from .grounding_contracts import EvidenceSelection
from .groq_client import MAX_RETRY_WAIT_SECONDS, GroqClient, GroqClientError, RetryableGroqError, retry_delay_seconds

ANSWER_CACHE_VERSION = "grounded-sql-v1"
MAX_ROW_BYTES = 12_000
MAX_DOCUMENT_BYTES = 16_000
MAX_SELECTED_DOCUMENTS = 6
SourceType = Literal["sql", "document"]


@dataclass(frozen=True)
class SqlAnswerCache:
    scope: str
    ttl: int
    question: str
    aliases: tuple[str, ...] = ()
    cache_version: str = DEFAULT_CACHE_VERSION
    allow_semantic: bool = True


@dataclass(frozen=True)
class PreparedRows:
    columns: tuple[str, ...]
    rows: tuple[tuple[SqlValue, ...], ...]
    database_row_limit_reached: bool
    rows_omitted: bool
    values_omitted: bool

    @property
    def partial(self) -> bool:
        return self.database_row_limit_reached or self.rows_omitted or self.values_omitted


def prepare_rows(results: SqlResultsPayload) -> PreparedRows:
    columns = tuple(
        column if is_safe_answer(column) else f"Column {index}"
        for index, column in enumerate(results["columns"], start=1)
    )
    rows = []
    remaining = MAX_ROW_BYTES
    values_omitted = list(columns) != results["columns"]
    for row in results["rows"]:
        safe = tuple(
            "Value omitted" if isinstance(value, str) and value.strip() and not is_safe_answer(value) else value
            for value in row
        )
        size = len(json.dumps(safe, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) + 1
        if size > remaining:
            break
        rows.append(safe)
        remaining -= size
        values_omitted |= list(safe) != row
    return PreparedRows(columns, tuple(rows), results["truncated"], len(rows) != len(results["rows"]), values_omitted)


def grouped_count_answer(results: SqlResultsPayload, *, employee_department_report: bool) -> str | None:
    """Render supported count results directly from SQLite evidence."""
    rows = results["rows"]
    columns = [column.casefold() for column in results["columns"]]
    if employee_department_report and columns == ["department_id", "department_name", "employee_count"]:
        rows = [row[1:] for row in rows]
        columns = columns[1:]
    if (
        results["truncated"] or not rows or len(columns) != 2
        or any(len(row) != 2 or type(row[1]) is not int or row[1] < 0 for row in rows)
    ):
        return None
    if employee_department_report and columns[0] in {"department", "department_name"} and all(
        isinstance(name, str) and is_safe_answer(name) for name, _ in rows
    ):
        heading, unit = "Here is the employee count for each department.", "employee"
    elif columns == ["enrollment_year", "student_count"] and all(type(year) is int for year, _ in rows):
        heading, unit = "The student counts by enrollment year are shown below.", "student"
    else:
        return None
    lines = [f"- {_display_value(label)}: {count} {unit if count == 1 else unit + 's'}" for label, count in rows]
    return heading + "\n\n" + "\n".join(lines)


def _display_value(value: SqlValue) -> str:
    if value is None:
        return "Not recorded"
    if isinstance(value, str):
        return " ".join(value.split()) or "Empty text"
    return str(value)


def _column_label(column: str, index: int) -> str:
    function = re.match(r"^(count|avg|sum|min|max)\(", column, re.IGNORECASE)
    if function:
        return {"count": "Count", "avg": "Average", "sum": "Sum", "min": "Minimum", "max": "Maximum"}[
            function[1].lower()
        ]
    if all(character.isalnum() or character in "_ " for character in column):
        label = " ".join(column.replace("_", " ").split())
        if label:
            return label[0].upper() + label[1:]
    return f"Column {index}"


def _render_sql(rows: PreparedRows, results: SqlResultsPayload, group_employees: bool) -> str:
    if not results["rows"]:
        return "The database returned no matching records."
    labels = tuple(_column_label(column, index) for index, column in enumerate(rows.columns, start=1))
    if not rows.rows:
        text = "The matching records are too large to show here."
    elif not rows.partial and (grouped := grouped_count_answer(results, employee_department_report=group_employees)):
        return grouped
    elif len(rows.rows) == 1:
        text = "\n".join(f"{label}: {_display_value(value)}" for label, value in zip(labels, rows.rows[0]))
    elif len(labels) == 1:
        text = f"{labels[0]}\n" + "\n".join(f"- {_display_value(row[0])}" for row in rows.rows)
    else:
        text = "\n".join(
            "- " + ", ".join(f"{label}: {_display_value(value)}" for label, value in zip(labels, row))
            for row in rows.rows
        )
    if rows.rows_omitted and rows.rows:
        text += f"\n\nShowing {len(rows.rows)} of {len(results['rows'])} returned records."
    if rows.database_row_limit_reached:
        text += "\n\nThe database result reached its row limit. More records may match."
    if rows.values_omitted:
        text += "\n\nSafety checks omitted some database content."
    return text


def _sql_section(
    evidence: SqlEvidence, rows: PreparedRows, *, group_employees: bool,
    tracker: TrackingAgent, cache: SqlAnswerCache | None, schema_identity: str,
    policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> tuple[GroundedSection, bool]:
    results = evidence.results.to_payload()
    label = "Database query"
    if evidence.source and evidence.source.tables:
        tables = ", ".join(table.table for table in evidence.source.tables)
        if is_safe_answer(tables):
            label = f"Database query ({tables})"
    citation = Citation(
        "sql", evidence.evidence_id, label, reference="S1",
        executed_at=evidence.source.executed_at if evidence.source else None,
    )
    if cache is None or cache.ttl <= 0 or rows.partial:
        return GroundedSection("sql", _render_sql(rows, results, group_employees), citation), False

    evidence_hash = answer_evidence_hash(evidence.query, results)
    scope = f"{cache.scope}:{ANSWER_CACHE_VERSION}:{group_employees}"
    primary = question_cache_key(cache.question, schema_identity, scope, cache_version=cache.cache_version)
    candidates = dict.fromkeys((cache.question, *cache.aliases)) if cache.allow_semantic else (cache.question,)
    for alias in candidates:
        key = question_cache_key(alias, schema_identity, scope, cache_version=cache.cache_version)
        cached = get_cached_answer(
            tracker.store_path, key, evidence_hash, cache_version=cache.cache_version,
        )
        if cached:
            cache_valid = (
                validate_sql_answer_text(cached, results, shown_rows=len(rows.rows), policy=policy).allowed
                if policy.validate_cached_responses
                else is_safe_answer(cached)
            )
            if cache_valid:
                if key != primary:
                    cache_answer(
                        tracker.store_path, primary, evidence_hash, cached, cache.ttl,
                        cache_version=cache.cache_version,
                    )
                return GroundedSection("sql", cached, citation), True
    text = _render_sql(rows, results, group_employees)
    if validate_sql_answer_text(text, results, shown_rows=len(rows.rows), policy=policy).allowed:
        cache_answer(
            tracker.store_path, primary, evidence_hash, text, cache.ttl,
            cache_version=cache.cache_version,
        )
    return GroundedSection("sql", text, citation), False


def _document_sections(
    chunks: tuple[DocumentChunk, ...], *, policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> dict[str, GroundedSection]:
    sections = {}
    seen = set()
    remaining = MAX_DOCUMENT_BYTES
    for chunk in chunks:
        text = chunk.text.strip()
        size = len(text.encode("utf-8"))
        if chunk.chunk_id in seen or size > remaining or not guard_document_chunk(chunk, principals=("answer_agent",), policy=policy):
            continue
        reference = f"D{len(sections) + 1}"
        citation = Citation(
            "document", chunk.chunk_id, f"{chunk.title} ({chunk.locator})", reference=reference,
            document_id=chunk.document_id, document_version=chunk.document_version,
            page_number=chunk.page_number, section=chunk.section,
        )
        sections[reference] = GroundedSection("document", text, citation)
        seen.add(chunk.chunk_id)
        remaining -= size
    return sections


def _validate_selection(
    raw: str, candidates: dict[str, GroundedSection], sql: GroundedSection | None, *, comparable_sql: bool,
) -> tuple[tuple[GroundedSection, ...], tuple[EvidenceConflict, ...]]:
    selection = EvidenceSelection.model_validate_json(raw)
    references = selection.document_ids
    if len(references) > MAX_SELECTED_DOCUMENTS or len(references) != len(set(references)):
        raise ValueError("Invalid selection length or duplicate evidence.")
    if any(reference not in candidates for reference in references):
        raise ValueError("Unknown document reference.")
    selected = {reference: candidates[reference] for reference in references}
    comparable = {**selected, **({"S1": sql} if comparable_sql and sql else {})}
    conflicts = []
    seen = set()
    for pair in selection.possible_conflicts:
        first, second = comparable.get(pair.first), comparable.get(pair.second)
        if (
            first is None or second is None or first.citation == second.citation
            or first.text.casefold() == second.text.casefold()
            or (first.source == second.source and first.citation.document_id == second.citation.document_id
                and first.citation.document_version == second.citation.document_version)
        ):
            raise ValueError("A disagreement must link two distinct, selected sources.")
        key = frozenset((pair.first, pair.second))
        if key not in seen and has_matching_disagreement(first.text, second.text):
            conflicts.append(EvidenceConflict(first.citation, second.citation))
            seen.add(key)
    return tuple(selected.values()), tuple(conflicts)


def _select_documents(
    inputs: GroundedAnswerInput, candidates: dict[str, GroundedSection], sql: GroundedSection | None,
    rows: PreparedRows | None, *, client: Callable[[], GroqClient], tracker: TrackingAgent, max_attempts: int,
) -> tuple[tuple[GroundedSection, ...], tuple[EvidenceConflict, ...]]:
    payload = {
        "question": inputs.request.original_question,
        "documents": [{
            "id": reference, "source": item.citation.label, "text": item.text,
        } for reference, item in candidates.items()],
    }
    comparable_sql = False
    if rows and rows.rows and not rows.partial:
        preview = [list(row) for row in rows.rows[:5]]
        if len(json.dumps(preview, ensure_ascii=False).encode("utf-8")) <= 1600:
            comparable_sql = len(rows.rows) == len(rows.columns) == 1
            payload["database"] = {
                "id": "S1" if comparable_sql else None,
                "columns": list(rows.columns),
                "rows": preview,
                "preview": len(preview) < len(rows.rows),
            }
    for attempt in range(1, max_attempts + 1):
        check_budget()
        tracker.record("answer", "running", "Selecting the document evidence that supports the answer.", attempt=attempt)
        try:
            raw = client().select_answer_evidence(EVIDENCE_ANSWER_PROMPT, payload)
            return _validate_selection(raw, candidates, sql, comparable_sql=comparable_sql)
        except (ValueError, RetryableGroqError) as exc:
            delay = retry_delay_seconds(exc, attempt) if isinstance(exc, RetryableGroqError) else 0
            if attempt == max_attempts or delay > MAX_RETRY_WAIT_SECONDS or not retry_fits(delay):
                break
            tracker.record("answer", "retrying", "Retrying evidence selection.", attempt=attempt)
            if delay:
                time.sleep(delay)
        except GroqClientError:
            break
    raise GroqClientError("The assistant could not verify which documents support the answer.")


def _compose(
    sections: tuple[GroundedSection, ...], coverage: AnswerCoverage, missing: tuple[SourceType, ...],
    conflicts: tuple[EvidenceConflict, ...] = (),
) -> FinalResponse:
    citations = tuple(section.citation for section in sections)
    if not sections:
        return FinalResponse("I couldn't find enough evidence to answer this question.", coverage=coverage, missing_sources=missing)
    parts = []
    for section in sections:
        ref = section.citation.reference
        if section.source == "sql":
            parts.append(f"**Database [{ref}]**\n{section.text}")
        else:
            parts.append(f"**Company document [{ref}]**\n“{section.text}”")
    for conflict in conflicts:
        first, second = conflict.first.reference, conflict.second.reference
        parts.append(f"Sources [{first}] and [{second}] may disagree. The evidence doesn't establish which applies.")
    if missing:
        names = {"sql": "database results", "document": "company document evidence"}
        parts.append("I could only answer part of the question. Missing evidence: " + ", ".join(names[item] for item in missing) + ".")
    sources = []
    for citation in citations:
        version = f", version {citation.document_version}" if citation.document_version else ""
        sources.append(f"- [{citation.reference}] {citation.label}{version}")
    parts.append("**Sources**\n" + "\n".join(sources))
    return FinalResponse("\n\n".join(parts), citations, sections, coverage, missing, conflicts)


def run_grounded_answer_agent(
    inputs: GroundedAnswerInput, *, client: Callable[[], GroqClient], tracker: TrackingAgent, max_attempts: int,
    cache: SqlAnswerCache | None = None, group_employees: bool = False,
    policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> GroundedAnswerOutput:
    """Assemble a cited answer from successful evidence for this request only."""
    check_budget()
    tracker.record("answer", "running", "Checking the evidence for the final answer.")
    request = inputs.request
    sql_output, rag_output = inputs.sql, inputs.rag
    wants_sql, wants_docs = request.intent in (Intent.SQL, Intent.BOTH), request.intent in (Intent.RAG, Intent.BOTH)
    sql = rows = None
    reused_answer = False
    if (wants_sql and sql_output and sql_output.request_id == request.request_id
            and sql_output.status is AgentStatus.SUCCEEDED and sql_output.evidence is not None):
        rows = prepare_rows(sql_output.evidence.results.to_payload())
        sql, reused_answer = _sql_section(
            sql_output.evidence, rows, group_employees=group_employees, tracker=tracker,
            cache=cache if not wants_docs else None, schema_identity=sql_output.schema_identity, policy=policy,
        )

    docs: tuple[GroundedSection, ...] = ()
    conflicts: tuple[EvidenceConflict, ...] = ()
    errors: tuple[AgentError, ...] = ()
    if (wants_docs and rag_output and rag_output.request_id == request.request_id
            and rag_output.status is AgentStatus.SUCCEEDED and (candidates := _document_sections(rag_output.chunks, policy=policy))):
        try:
            docs, conflicts = _select_documents(inputs, candidates, sql, rows, client=client, tracker=tracker,
                                                max_attempts=max_attempts)
        except GroqClientError as exc:
            errors = (AgentError("evidence_selection_failed", str(exc), "answer"),)

    missing: tuple[SourceType, ...] = (
        (("sql",) if wants_sql and sql is None else ()) + (("document",) if wants_docs and not docs else ())
    )
    sections = ((sql,) if sql else ()) + docs
    if not sections:
        if not errors:
            tracker.record("answer", "completed", "No evidence supported a response.")
        return GroundedAnswerOutput(
            request_id=request.request_id, status=AgentStatus.FAILED if errors else AgentStatus.NO_EVIDENCE,
            errors=errors, response=None if errors else _compose((), AnswerCoverage.INSUFFICIENT, missing),
        )
    coverage = AnswerCoverage.SUPPORTED
    if missing or (rows and rows.partial):
        coverage = AnswerCoverage.PARTIAL
    elif rows and not rows.rows and not docs:
        coverage = AnswerCoverage.EMPTY
    tracker.record(
        "answer", "completed", "Prepared a cited answer from the available evidence.",
        metadata={"answer_cache_hit": True, "question_cache_hit": True} if reused_answer else None,
    )
    return GroundedAnswerOutput(
        request_id=request.request_id, status=AgentStatus.SUCCEEDED, errors=errors,
        response=_compose(sections, coverage, missing, conflicts),
    )
