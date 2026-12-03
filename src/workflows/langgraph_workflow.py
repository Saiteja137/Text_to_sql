from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph

from ..agents.groq_client import (
    MAX_RETRY_WAIT_SECONDS, GroqClientError, RetryableGroqError, SqlGenerator, retry_delay_seconds,
)
from ..agents.execution_budget import check_budget, retry_fits
from ..config.sql_policy import COLLEGE_SQL_POLICY, SqlAccessPolicy
from ..storage.database import read_schema, schema_cache_identity
from ..observability.tracking import TrackingAgent, discard_progress
from ..storage.query_cache import DEFAULT_CACHE_VERSION, cache_sql, get_cached_sql
from ..validation.prompt_safety import is_suspicious
from ..validation.sql_safety import SqlValidationError, ValidationStage, validate_read_only_sql


class WorkflowState(TypedDict):
    question: str
    schema_identity: str
    prompt_schema: str
    full_prompt_schema: str
    attempts: int
    sql: str
    feedback: str
    validation_error: str
    relevant: bool
    unsupported: bool
    exhausted: bool
    cache_hit: bool
    matched_cache_question: str
    model_error: str
    retry_delay: float


class GenerationError(RuntimeError):
    def __init__(self, message: str, *, attempts: int | None = None, stage: str = "generation") -> None:
        super().__init__(message)
        self.attempts = attempts
        self.stage = stage


class UnsupportedQuestion(GenerationError):
    """The model identified a request that the database cannot answer."""


logger = logging.getLogger(__name__)


def run_sql_workflow(
    *,
    question: str,
    database_path: str,
    max_attempts: int,
    query_timeout_seconds: float,
    client: SqlGenerator,
    tracker: TrackingAgent | None = None,
    policy: SqlAccessPolicy = COLLEGE_SQL_POLICY,
    cache_store_path: Path | None = None,
    cache_model: str = "",
    cache_ttl_seconds: int = 0,
    cache_version: str = DEFAULT_CACHE_VERSION,
    schema_cache_ttl_seconds: float = 300.0,
    cache_question: str | None = None,
    equivalent_questions: tuple[str, ...] = (),
    conversation_history: str = "",
    memory_examples: str = "",
    question_cache_context: str = "",
    document_context: str = "",
) -> tuple[str, int, str]:
    if not 1 <= max_attempts <= 3:
        raise ValueError("The SQL workflow supports 1 to 3 attempts.")
    path = Path(database_path)
    cache_question = cache_question or question
    record = tracker.record if tracker is not None else discard_progress

    def load_schema(state: WorkflowState) -> dict[str, str]:
        started = time.monotonic()
        record("schema", "running", "Reading approved tables, columns, and relationships.")
        try:
            schema = read_schema(
                path, policy=policy, question=state["question"], timeout_seconds=query_timeout_seconds,
                cache_ttl_seconds=schema_cache_ttl_seconds,
            )
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            elapsed = time.monotonic() - started
            logger.error("Database schema retrieval failed elapsed_seconds=%.1f error=%s", elapsed, exc)
            record("schema", "failed", f"Could not retrieve database schema: {exc}")
            raise
        elapsed = time.monotonic() - started
        logger.info(
            "Database schema retrieved successfully elapsed_seconds=%.1f schema_characters=%s",
            elapsed,
            len(schema.prompt),
        )
        record(
            "schema",
            "completed",
            f"Prepared the SQLite schema snapshot ({len(schema.prompt)} characters).",
            metadata={"schema": schema.prompt},
        )
        return {"prompt_schema": schema.prompt, "full_prompt_schema": schema.full_prompt}

    def lookup_cache(_: WorkflowState) -> dict[str, object]:
        if cache_store_path is None or cache_ttl_seconds <= 0:
            return {}
        record("cache", "running", "Checking exact and verified equivalent questions against the approved database catalog.")
        identity = schema_cache_identity(path, query_timeout_seconds, policy)
        cached_sql = None
        for candidate in dict.fromkeys((cache_question, *equivalent_questions)):
            cached_sql = get_cached_sql(
                cache_store_path, candidate, identity, cache_model, cache_version=cache_version,
            )
            if cached_sql is not None:
                break
        if cached_sql is None:
            record("cache", "completed", "No live SQL cache entry matched this question, conversation scope, and database catalog.")
            return {"schema_identity": identity}
        if is_suspicious(cached_sql):
            record("cache", "completed", "Cached SQL failed the output safety check. Generating fresh SQL.")
            return {"schema_identity": identity}
        record(
            "cache", "completed", "Found validated SQL for the question. Checking it against the live database.",
            metadata={"sql": cached_sql, "cache_hit": True},
        )
        return {"schema_identity": identity, "sql": cached_sql, "relevant": True, "cache_hit": True, "matched_cache_question": candidate}

    def generate(state: WorkflowState) -> dict[str, object]:
        check_budget()
        attempt = state["attempts"] + 1
        logger.info(
            "Starting combined SQL generation and relevance check attempt=%s", attempt
        )
        record(
            "generation",
            "running",
            "Sending one Groq request to generate and self-check SQL.",
            attempt=attempt,
        )
        started = time.monotonic()
        try:
            generated = client.generate_and_evaluate(
                state["question"], state["prompt_schema"], state["sql"], state["feedback"],
                conversation_history, memory_examples, question_cache_context,
                *((document_context,) if document_context else ()),
            )
        except RetryableGroqError as exc:
            delay = retry_delay_seconds(exc, attempt)
            if attempt < max_attempts and delay <= MAX_RETRY_WAIT_SECONDS and retry_fits(delay):
                record("generation", "retrying", str(exc), attempt=attempt)
                return {"attempts": attempt, "model_error": str(exc), "retry_delay": delay}
            attempt_label = "attempt" if attempt == 1 else "attempts"
            message = f"SQL generation stopped after {attempt} {attempt_label}. {exc} Try again later."
            if attempt < max_attempts:
                message = f"{exc} Try again in at least {delay:g} seconds."
            record("generation", "failed", message, attempt=attempt)
            raise GenerationError(message, attempts=attempt) from exc
        except GroqClientError as exc:
            logger.error(
                "SQL generation and relevance check failed attempt=%s "
                "elapsed_seconds=%.1f error=%s",
                attempt,
                time.monotonic() - started,
                exc,
            )
            record("generation", "failed", str(exc), attempt=attempt)
            raise
        elapsed = time.monotonic() - started
        logger.info(
            "Combined Groq response received attempt=%s relevant=%s "
            "elapsed_seconds=%.1f sql_characters=%s",
            attempt,
            generated.relevant,
            elapsed,
            len(generated.sql),
        )
        record(
            "generation",
            "completed",
            f"Combined generation and relevance check completed ({elapsed:.1f}s).",
            attempt=attempt,
            metadata={"sql": generated.sql, "relevant": generated.relevant},
        )
        evaluation_reason = generated.reason or (
            "The query is relevant."
            if generated.relevant
            else "The request is not answerable from this schema."
        )
        unsupported = not generated.relevant and not generated.sql.strip()
        record(
            "evaluation",
            "completed" if generated.relevant or unsupported else "retrying",
            evaluation_reason,
            attempt=attempt,
            metadata={"unsupported_question": unsupported},
        )
        return {
            "sql": generated.sql,
            "attempts": attempt,
            "relevant": generated.relevant,
            "unsupported": unsupported,
            "feedback": "" if generated.relevant else evaluation_reason,
            "validation_error": "",
            "cache_hit": False,
            "model_error": "",
        }

    def validate(state: WorkflowState) -> dict[str, str | bool]:
        check_budget()
        attempt = state["attempts"]

        def record_start(stage: ValidationStage) -> None:
            record(
                "validation",
                "running",
                f"Checking SQL {stage}.",
                attempt=attempt,
                metadata={"check": stage},
            )

        def record_pass(stage: ValidationStage) -> None:
            record(
                "validation",
                "completed",
                f"{stage.capitalize()} validation passed.",
                attempt=attempt,
                metadata={"check": stage},
            )

        try:
            validate_read_only_sql(
                state["sql"], path, query_timeout_seconds, policy=policy,
                on_start=record_start, on_pass=record_pass,
            )
        except SqlValidationError as exc:
            message = str(exc)
            record(
                "validation",
                "retrying",
                message,
                attempt=attempt,
                metadata={"check": exc.stage},
            )
            return {
                "validation_error": message,
                "feedback": message,
                "relevant": False,
            }
        return {"validation_error": ""}

    def retry_or_finish(state: WorkflowState) -> dict[str, bool | str]:
        exhausted = state["attempts"] >= max_attempts
        prompt_schema = state["prompt_schema"]
        if not exhausted:
            model_error = state["model_error"]
            delay = state["retry_delay"] if model_error else 0
            detail = "Sending the original question, system instructions, schema, previous SQL, and error feedback to the model."
            if model_error:
                detail = f"Retrying the model in {delay:g} seconds. {model_error}"
            can_widen = prompt_schema != state["full_prompt_schema"]
            if can_widen and (state["unsupported"] or state["validation_error"].startswith("Schema validation failed:")):
                prompt_schema = state["full_prompt_schema"]
                record("schema", "completed", "Expanded to the full approved schema for the next attempt.", metadata={
                    "schema": prompt_schema,
                })
            record(
                "retry",
                "running",
                detail,
                attempt=state["attempts"],
            )
            if delay:
                time.sleep(delay)
        return {"exhausted": exhausted, "prompt_schema": prompt_schema}

    def finish(state: WorkflowState) -> dict[str, bool]:
        record(
            "workflow", "running", "Preparing validated SQL for read-only execution.",
            attempt=state["attempts"],
        )
        if (
            cache_store_path is not None
            and cache_ttl_seconds > 0
            and (not state["cache_hit"] or state["matched_cache_question"] != cache_question)
        ):
            cache_sql(
                cache_store_path,
                cache_question,
                state["schema_identity"],
                cache_model,
                state["sql"],
                cache_ttl_seconds,
                cache_version=cache_version,
            )
        record(
            "workflow",
            "completed",
            "SQL passed validation and relevance evaluation.",
            attempt=state["attempts"],
            metadata={"sql": state["sql"]},
        )
        return {}

    def after_generation(state: WorkflowState) -> str:
        if state["unsupported"]:
            if state["attempts"] < max_attempts and state["prompt_schema"] != state["full_prompt_schema"]:
                return "retry"
            return "unsupported"
        if state["model_error"]:
            return "retry"
        return "validate" if state["relevant"] or state["sql"] else "retry"

    def after_validation(state: WorkflowState) -> str:
        if state["relevant"] and not state["validation_error"]:
            return "finish"
        return "load_schema" if state["cache_hit"] else "retry"

    def after_retry(state: WorkflowState) -> str:
        return "end" if state["exhausted"] else "generate"

    graph = StateGraph(WorkflowState)
    graph.add_node("lookup_cache", lookup_cache)
    graph.add_node("load_schema", load_schema)
    graph.add_node("generate", generate)
    graph.add_node("validate", validate)
    graph.add_node("retry", retry_or_finish)
    graph.add_node("finish", finish)
    graph.set_entry_point("lookup_cache")
    graph.add_conditional_edges("lookup_cache", lambda state: "validate" if state["cache_hit"] else "load_schema", ["validate", "load_schema"])
    graph.add_edge("load_schema", "generate")
    graph.add_conditional_edges(
        "generate", after_generation, {"validate": "validate", "retry": "retry", "unsupported": END}
    )
    graph.add_conditional_edges("validate", after_validation, {"retry": "retry", "finish": "finish", "load_schema": "load_schema"})
    graph.add_conditional_edges("retry", after_retry, {"generate": "generate", "end": END})
    graph.add_edge("finish", END)

    initial_state: WorkflowState = {
        "question": question,
        "schema_identity": "",
        "prompt_schema": "",
        "full_prompt_schema": "",
        "attempts": 0,
        "sql": "",
        "feedback": "",
        "validation_error": "",
        "relevant": False,
        "unsupported": False,
        "exhausted": False,
        "cache_hit": False,
        "matched_cache_question": "",
        "model_error": "",
        "retry_delay": 0,
    }
    try:
        state = graph.compile().invoke(initial_state)
    except GroqClientError as exc:
        logger.error("LangGraph workflow could not complete its Groq request: %s", exc)
        raise
    if state["unsupported"]:
        raise UnsupportedQuestion("The request cannot be answered using the college database.", attempts=state["attempts"])
    if not state["relevant"] or state["exhausted"]:
        attempts = state["attempts"]
        attempt_label = "attempt" if attempts == 1 else "attempts"
        message = (
            f"Could not produce a valid read-only query after {attempts} {attempt_label}. "
            "No query was executed. Try rephrasing the question with the data and filters you need. "
            f"Last issue: {state['feedback']}"
        )
        record("workflow", "failed", message, attempt=attempts)
        stage = "validation" if state["validation_error"] else "generation"
        raise GenerationError(message, attempts=attempts, stage=stage)
    return state["sql"], state["attempts"], state["schema_identity"]
