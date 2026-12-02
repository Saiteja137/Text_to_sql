from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph

from .database import get_schema
from .openai_client import OpenAIClient, OpenAIClientError
from .sql_safety import SqlValidationError, ValidationStage, validate_read_only_sql
from .tracking import TrackingAgent, cache_sql, get_cached_sql


class WorkflowState(TypedDict):
    question: str
    schema: str
    attempts: int
    sql: str
    feedback: str
    validation_error: str
    relevant: bool
    exhausted: bool
    cache_hit: bool


class GenerationError(RuntimeError):
    pass


logger = logging.getLogger(__name__)


def run_sql_workflow(
    *,
    question: str,
    database_path: str,
    max_attempts: int,
    query_timeout_seconds: float,
    client: OpenAIClient,
    tracker: TrackingAgent,
    cache_store_path: Path | None = None,
    cache_model: str = "",
    cache_ttl_seconds: int = 0,
    conversation_history: str = "",
    memory_examples: str = "",
) -> tuple[str, int, str]:
    path = Path(database_path)

    def load_schema(_: WorkflowState) -> dict[str, str]:
        started = time.monotonic()
        tracker.record("schema", "running", "Reading tables, columns, and relationships.")
        try:
            schema = get_schema(path)
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            elapsed = time.monotonic() - started
            logger.error("Database schema retrieval failed elapsed_seconds=%.1f error=%s", elapsed, exc)
            tracker.record("schema", "failed", f"Could not retrieve database schema: {exc}")
            raise
        elapsed = time.monotonic() - started
        logger.info(
            "Database schema retrieved successfully elapsed_seconds=%.1f schema_characters=%s",
            elapsed,
            len(schema),
        )
        tracker.record(
            "schema",
            "completed",
            f"Database schema retrieved successfully ({len(schema)} characters).",
        )
        return {"schema": schema}

    def generate(state: WorkflowState) -> dict[str, object]:
        attempt = state["attempts"] + 1
        if attempt == 1 and cache_store_path is not None and cache_ttl_seconds > 0:
            tracker.record("cache", "running", "Looking up SQL for this question and schema.")
            cached_sql = get_cached_sql(
                cache_store_path, state["question"], state["schema"], cache_model
            )
            if cached_sql is not None:
                tracker.record(
                    "cache",
                    "completed",
                    "Reused validated SQL from the query cache.",
                    attempt=attempt,
                    metadata={"sql": cached_sql, "cache_hit": True},
                )
                return {
                    "sql": cached_sql,
                    "attempts": attempt,
                    "relevant": True,
                    "feedback": "",
                    "validation_error": "",
                    "cache_hit": True,
                }
            tracker.record("cache", "completed", "No cached SQL matched this question and schema.")
        logger.info(
            "Starting combined SQL generation and relevance check attempt=%s", attempt
        )
        tracker.record(
            "generation",
            "running",
            "Sending one OpenAI request to generate and self-check SQL.",
            attempt=attempt,
        )
        started = time.monotonic()
        try:
            generated = client.generate_and_evaluate(
                state["question"], state["schema"], state["sql"], state["feedback"],
                conversation_history, memory_examples,
            )
        except OpenAIClientError as exc:
            logger.error(
                "SQL generation and relevance check failed attempt=%s "
                "elapsed_seconds=%.1f error=%s",
                attempt,
                time.monotonic() - started,
                exc,
            )
            tracker.record("generation", "failed", str(exc), attempt=attempt)
            raise
        elapsed = time.monotonic() - started
        logger.info(
            "Combined OpenAI response received attempt=%s relevant=%s "
            "elapsed_seconds=%.1f sql_characters=%s",
            attempt,
            generated.relevant,
            elapsed,
            len(generated.sql),
        )
        tracker.record(
            "generation",
            "completed",
            f"Combined generation and relevance check completed ({elapsed:.1f}s).",
            attempt=attempt,
            metadata={"sql": generated.sql, "relevant": generated.relevant},
        )
        tracker.record(
            "evaluation",
            "completed" if generated.relevant else "retrying",
            generated.reason or (
                "The query is relevant."
                if generated.relevant
                else "The request is not answerable from this schema."
            ),
            attempt=attempt,
        )
        return {
            "sql": generated.sql,
            "attempts": attempt,
            "relevant": generated.relevant,
            "feedback": "" if generated.relevant else generated.reason,
            "validation_error": "",
            "cache_hit": False,
        }

    def validate(state: WorkflowState) -> dict[str, str | bool]:
        attempt = state["attempts"]

        def record_start(stage: ValidationStage) -> None:
            tracker.record(
                "validation",
                "running",
                f"Checking SQL {stage}.",
                attempt=attempt,
                metadata={"check": stage},
            )

        def record_pass(stage: ValidationStage) -> None:
            tracker.record(
                "validation",
                "completed",
                f"{stage.capitalize()} validation passed.",
                attempt=attempt,
                metadata={"check": stage},
            )

        try:
            validate_read_only_sql(
                state["sql"], path, query_timeout_seconds,
                on_start=record_start, on_pass=record_pass,
            )
        except SqlValidationError as exc:
            message = str(exc)
            tracker.record(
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

    def retry_or_finish(state: WorkflowState) -> dict[str, bool]:
        exhausted = state["attempts"] >= max_attempts
        if exhausted:
            message = (
                f"SQL did not pass validation and relevance self-check after "
                f"{state['attempts']} attempt(s). Last feedback: {state['feedback']}"
            )
            tracker.record("workflow", "failed", message, attempt=state["attempts"])
        else:
            tracker.record(
                "retry", "running", "Returning the rejected SQL and feedback to the model.",
                attempt=state["attempts"],
            )
        return {"exhausted": exhausted}

    def finish(state: WorkflowState) -> dict[str, bool]:
        tracker.record(
            "workflow", "running", "Preparing validated SQL for read-only execution.",
            attempt=state["attempts"],
        )
        if (
            cache_store_path is not None
            and cache_ttl_seconds > 0
            and not state["cache_hit"]
        ):
            cache_sql(
                cache_store_path,
                state["question"],
                state["schema"],
                cache_model,
                state["sql"],
                cache_ttl_seconds,
            )
        tracker.record(
            "workflow",
            "completed",
            "SQL passed validation and relevance evaluation.",
            attempt=state["attempts"],
            metadata={"sql": state["sql"]},
        )
        return {}

    def after_generation(state: WorkflowState) -> str:
        return "validate" if state["relevant"] or state["sql"] else "retry"

    def after_validation(state: WorkflowState) -> str:
        return "finish" if state["relevant"] and not state["validation_error"] else "retry"

    def after_retry(state: WorkflowState) -> str:
        return "end" if state["exhausted"] else "generate"

    graph = StateGraph(WorkflowState)
    graph.add_node("load_schema", load_schema)
    graph.add_node("generate", generate)
    graph.add_node("validate", validate)
    graph.add_node("retry", retry_or_finish)
    graph.add_node("finish", finish)
    graph.set_entry_point("load_schema")
    graph.add_edge("load_schema", "generate")
    graph.add_conditional_edges(
        "generate", after_generation, {"validate": "validate", "retry": "retry"}
    )
    graph.add_conditional_edges("validate", after_validation, {"retry": "retry", "finish": "finish"})
    graph.add_conditional_edges("retry", after_retry, {"generate": "generate", "end": END})
    graph.add_edge("finish", END)

    initial_state: WorkflowState = {
        "question": question,
        "schema": "",
        "attempts": 0,
        "sql": "",
        "feedback": "",
        "validation_error": "",
        "relevant": False,
        "exhausted": False,
        "cache_hit": False,
    }
    try:
        state = graph.compile().invoke(initial_state)
    except OpenAIClientError as exc:
        logger.error("LangGraph workflow could not complete its OpenAI request: %s", exc)
        raise
    if not state["relevant"] or state["exhausted"]:
        raise GenerationError(
            f"SQL did not pass validation and relevance self-check after "
            f"{state['attempts']} attempt(s). Last feedback: {state['feedback']}"
        )
    return state["sql"], state["attempts"], state["schema"]
