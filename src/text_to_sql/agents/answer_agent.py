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

MAX_EVIDENCE_ROWS = 40
MAX_ROW_BYTES = 12_000


def build_answer_evidence(
    question: str, sql: str, results: dict[str, Any], *,
    conversation_history: str = "", memory_examples: str = "",
) -> tuple[str, bool]:
    rows = results["rows"]
    included = []
    remaining = MAX_ROW_BYTES
    for row in rows[:MAX_EVIDENCE_ROWS]:
        size = len(json.dumps(row, ensure_ascii=False).encode("utf-8")) + 2
        if size > remaining:
            break
        included.append(row)
        remaining -= size
    partial = results["truncated"] or len(included) < len(rows)
    evidence = json.dumps({
        "question": question,
        "executed_sql": sql,
        "columns": results["columns"],
        "rows": included,
        "rows_returned_by_app": len(rows),
        "results_are_partial": partial,
        "conversation_history": json.loads(conversation_history or "[]"),
        "relevant_past_turns": json.loads(memory_examples or "[]"),
    }, ensure_ascii=False)
    return evidence, partial


def generate_answer(
    client: GroqClient, tracker: TrackingAgent, question: str, sql: str,
    results: dict[str, Any], max_attempts: int,
    *, conversation_history: str = "", memory_examples: str = "",
) -> str:
    evidence, partial = build_answer_evidence(
        question, sql, results, conversation_history=conversation_history, memory_examples=memory_examples,
    )
    for attempt in range(1, max_attempts + 1):
        tracker.record("answer", "running", f"Writing an answer from the query results (attempt {attempt}).")
        try:
            answer = client.answer_question(evidence)
        except RetryableGroqError as exc:
            delay = retry_delay_seconds(exc, attempt)
            if attempt == max_attempts or delay > MAX_RETRY_WAIT_SECONDS:
                raise GroqClientError(
                    f"Could not write an answer after {attempt} attempt(s). {exc} "
                    "The query results are available in Graph View."
                ) from exc
            tracker.record("answer", "retrying", f"{exc} Retrying the answer in {delay:g} seconds.")
            time.sleep(delay)
        except GroqClientError as exc:
            raise GroqClientError(f"Could not write an answer. {exc} The query results are available in Graph View.") from exc
        else:
            if partial:
                answer += "\n\nThis answer is based on a limited view of the query results."
            tracker.record("answer", "completed", "The answer was generated from the available query results.")
            return answer
    raise ValueError("The answer agent requires at least one attempt.")
