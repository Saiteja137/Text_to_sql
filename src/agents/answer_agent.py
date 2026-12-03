from __future__ import annotations

import json
import time
from typing import Any

from .groq_client import (
    MAX_RETRY_WAIT_SECONDS,
    GroqClient,
    GroqClientError,
    RetryableGroqError,
    retry_delay_seconds,
)
from ..observability.tracking import TrackingAgent
from ..validation.prompt_safety import is_safe_answer, scrub_prompt_data

ANSWER_CACHE_VERSION = "answer-style-v4"
MAX_ROW_BYTES = 12_000
COMPACT_JSON = {"ensure_ascii": False, "separators": (",", ":")}


def grouped_count_answer(results: dict[str, Any], *, employee_department_report: bool) -> str | None:
    """Render supported count results directly from SQLite evidence."""
    rows = results["rows"]
    columns = [str(column).casefold() for column in results["columns"]]
    if employee_department_report and columns == ["department_id", "department_name", "employee_count"]:
        rows = [row[1:] for row in rows]
        columns = columns[1:]
    if (
        results["truncated"] or not rows or len(columns) != 2
        or any(type(count) is not int or count < 0 for _, count in rows)
        or scrub_prompt_data(rows) != rows
    ):
        return None
    if employee_department_report and columns[0] in {"department", "department_name"} and all(
        isinstance(name, str) for name, _ in rows
    ):
        heading, unit = "Here is the employee count for each department.", "employee"
    elif columns == ["enrollment_year", "student_count"] and all(type(year) is int for year, _ in rows):
        heading, unit = "The student counts by enrollment year are shown below.", "student"
    else:
        return None
    lines = [f"- {label}: {count} {unit if count == 1 else unit + 's'}" for label, count in rows]
    answer = heading + "\n\n" + "\n".join(lines)
    return answer if is_safe_answer(answer) else None


def _question_excerpt(turn: dict[str, Any]) -> dict[str, str]:
    return {"question": turn["question"][:350]}


def build_answer_evidence(
    question: str, sql: str, results: dict[str, Any], *,
    conversation_history: str = "", memory_examples: str = "",
) -> tuple[str, bool]:
    rows = results["rows"]
    included = []
    remaining = MAX_ROW_BYTES
    for row in rows:
        size = len(json.dumps(row, **COMPACT_JSON).encode("utf-8")) + 1
        if size > remaining:
            break
        included.append(row)
        remaining -= size
    partial = results["truncated"] or len(included) < len(rows)
    payload = {
        "question": question,
        "executed_sql": sql,
        "columns": results["columns"],
        "rows": included,
        "rows_returned_by_app": len(rows),
        "rows_in_evidence": len(included),
        "database_row_limit_reached": results["truncated"],
        "results_are_partial": partial,
    }
    if conversation_history:
        payload["conversation_history"] = [
            _question_excerpt(turn) for turn in json.loads(conversation_history)[-2:]
        ]
    if memory_examples:
        payload["relevant_past_turns"] = [
            _question_excerpt(turn) for turn in json.loads(memory_examples)[:1]
        ]
    safe_payload = scrub_prompt_data(payload)
    if safe_payload != payload:
        safe_payload["context_values_omitted"] = True
        if safe_payload["rows"] != included or safe_payload["columns"] != results["columns"]:
            partial = True
            safe_payload["results_are_partial"] = True
            safe_payload["result_values_omitted"] = True
    return json.dumps(safe_payload, **COMPACT_JSON), partial


def generate_answer(
    client: GroqClient, tracker: TrackingAgent, question: str, sql: str,
    results: dict[str, Any], max_attempts: int,
    *, conversation_history: str = "", memory_examples: str = "",
) -> str:
    evidence, partial = build_answer_evidence(
        question, sql, results, conversation_history=conversation_history, memory_examples=memory_examples,
    )
    for attempt in range(1, max_attempts + 1):
        last_published = float("-inf")

        def publish(draft: str) -> None:
            nonlocal last_published
            now = time.monotonic()
            if now - last_published >= 0.08:
                tracker.publish_answer_draft(draft)
                last_published = now

        tracker.record("answer", "running", f"Writing an answer from the query results (attempt {attempt}).")
        try:
            answer = client.answer_question(evidence, on_text=publish)
        except RetryableGroqError as exc:
            delay = retry_delay_seconds(exc, attempt)
            if attempt == max_attempts or delay > MAX_RETRY_WAIT_SECONDS:
                raise GroqClientError(
                    f"Could not write an answer after {attempt} attempt(s). {exc} "
                    "The query results are available in Graph View."
                ) from exc
            tracker.publish_answer_draft(None)
            tracker.record("answer", "retrying", f"{exc} Retrying the answer in {delay:g} seconds.")
            time.sleep(delay)
        except GroqClientError as exc:
            raise GroqClientError(f"Could not write an answer. {exc} The query results are available in Graph View.") from exc
        else:
            if partial:
                coverage = json.loads(evidence)
                included = coverage["rows_in_evidence"]
                returned = coverage["rows_returned_by_app"]
                if included < returned:
                    answer += f"\n\nShowing {included} of {returned} available entries. See Graph View for the rest."
                if coverage["database_row_limit_reached"]:
                    answer += "\n\nThere are more entries than can be shown here. Narrow your question for a complete list."
                if coverage.get("result_values_omitted"):
                    answer += "\n\nSafety checks omitted some result values."
            tracker.record("answer", "completed", "The answer was generated from the available query results.")
            return answer
    raise ValueError("The answer agent requires at least one attempt.")
