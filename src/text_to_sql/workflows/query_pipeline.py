"""Run one accepted query from memory retrieval to its final response."""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
from pathlib import Path

from ..agents.answer_agent import generate_answer, grouped_count_answer
from ..agents.chat_context import context_counter
from ..agents.groq_client import GroqClient, GroqClientError
from ..config.settings import Settings
from ..storage.conversations import get_previous_repeat
from ..storage.database import execute_read_only
from ..storage.query_cache import answer_cache_key, cache_answer, get_cached_answer
from ..observability.tracking import TrackingAgent
from .langgraph_workflow import GenerationError, run_sql_workflow
from .memory_retrieval import retrieve_memory
from .question_intent import EMPLOYEES_BY_DEPARTMENT, count_intent

logger = logging.getLogger(__name__)
CONTEXT_REFERENCE = re.compile(
    r"^(?:and|also|what about)\b"
    r"|\b(?:it|they|them|this|that|those|these|same|previous|earlier|above|again|instead|more"
    r"|today|yesterday|tomorrow|latest|current|now|last)\b",
    re.IGNORECASE,
)


def run_pipeline(
    settings: Settings, run_id: str, question: str,
    session_id: str | None, workspace_id: str | None,
) -> None:
    state_path = Path(settings["STATE_DB_PATH"])
    tracker = TrackingAgent(state_path, run_id)
    stage = "workflow"
    try:
        recent, examples = "", ""
        equivalent_questions: tuple[str, ...] = ()
        intent = count_intent(question)
        previous = None
        cache_ttl = settings["QUERY_CACHE_TTL_SECONDS"]
        reusable_question = cache_ttl > 0 and not CONTEXT_REFERENCE.search(question)
        cache_model = f"groq:{settings['GROQ_MODEL']}"
        if session_id and workspace_id:
            if reusable_question and intent is None:
                previous = get_previous_repeat(
                    state_path, workspace_id, session_id, run_id, question, cache_ttl,
                )
            stage = "memory"
            tracker.record("memory", "running", "Retrieving conversation history and relevant past queries.")
            context_limit = settings["CHAT_CONTEXT_MAX_TOKENS"]
            count_tokens, estimated = context_counter(settings["GROQ_MODEL"])
            memory = retrieve_memory(
                state_path, workspace_id, session_id, run_id, question,
                max_tokens=context_limit, count_tokens=count_tokens,
                semantic_enabled=settings["MEMORY_EMBEDDINGS_ENABLED"],
            )
            recent, examples = ("" if intent else memory.history), memory.examples
            if intent:
                equivalent_questions = (question, *memory.equivalent_questions)
            context_used = count_tokens(recent) + count_tokens(examples)
            scope = hashlib.sha256(f"{workspace_id}\0{recent}".encode()).hexdigest()
            cache_model = f"{cache_model}:chat:{scope}"
            if memory.repeated_question:
                memory_detail = "Found an equivalent question in conversation memory."
            elif recent or examples:
                memory_detail = f"Loaded conversation memory ({memory.mode})."
            else:
                memory_detail = "No relevant memory found."
            tracker.record(
                "memory", "completed",
                memory_detail,
                metadata={
                    "memory_mode": memory.mode,
                    "repeated_question": memory.repeated_question,
                    "context": {
                        "used_tokens": context_used,
                        "max_tokens": context_limit,
                        "estimated": estimated,
                    },
                },
            )
            stage = "workflow"
        client = GroqClient(
            settings["GROQ_API_KEY"], settings["GROQ_MODEL"], settings["GROQ_TIMEOUT_SECONDS"],
            on_usage=tracker.record_model_call,
        )
        sql, attempts, schema = run_sql_workflow(
            question=question,
            database_path=str(settings["DATABASE_PATH"]),
            max_attempts=settings["MAX_GENERATION_ATTEMPTS"],
            query_timeout_seconds=settings["QUERY_TIMEOUT_SECONDS"],
            client=client,
            tracker=tracker,
            cache_store_path=state_path,
            cache_model=cache_model,
            cache_ttl_seconds=cache_ttl,
            cache_question=intent,
            equivalent_questions=equivalent_questions,
            repeated_sql=previous.sql if previous else None,
            conversation_history=recent,
            memory_examples=examples,
        )
        stage = "execution"
        tracker.record(
            "execution",
            "running",
            "Executing the validated query through a read-only connection.",
            attempt=attempts,
            metadata={"sql": sql},
        )
        results = execute_read_only(
            Path(settings["DATABASE_PATH"]),
            sql,
            settings["QUERY_TIMEOUT_SECONDS"],
            settings["MAX_RESULT_ROWS"],
        )
        tracker.record(
            "execution",
            "completed",
            "Query executed successfully through a read-only connection.",
            attempt=attempts,
            metadata={"results": results},
        )
        answer = None
        if session_id:
            stage = "answer"
            grounded_count = grouped_count_answer(results, employee_department_report=intent == EMPLOYEES_BY_DEPARTMENT)
            answer_model = f"{cache_model}:grounded-count-v1" if grounded_count else cache_model
            answer_key = (
                answer_cache_key(intent or " ".join(question.casefold().split()), schema, answer_model, sql, results)
                if workspace_id and reusable_question and not results["truncated"] else None
            )
            if answer_key is not None:
                answer = get_cached_answer(state_path, answer_key)
            if (
                answer is None and grounded_count is None and answer_key is not None and previous
                and previous.sql == sql and previous.results == results
            ):
                answer = previous.answer
            if answer is not None:
                tracker.record(
                    "answer", "completed", "Reused a cached answer after confirming the fresh query returned the same rows.",
                    metadata={"answer_cache_hit": True},
                )
            else:
                if grounded_count is not None:
                    answer = grounded_count
                    tracker.record("answer", "completed", "Formatted grouped counts directly from the fresh query rows.")
                else:
                    answer = generate_answer(
                        client, tracker, question, sql, results, settings["MAX_GENERATION_ATTEMPTS"],
                        conversation_history=recent, memory_examples=examples,
                    )
                if answer_key is not None:
                    cache_answer(state_path, answer_key, answer, cache_ttl)
        stage = "response"
        tracker.record("response", "running", "Publishing the completed response.")
        tracker.record(
            "response",
            "completed",
            "The chat answer is ready." if answer else "Query results are ready.",
            metadata={"answer": answer},
        )
    except GenerationError:
        # The workflow already recorded the final error and attempt count.
        return
    except (GroqClientError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        logger.error("Query workflow failed run_id=%s error=%s", run_id, exc)
        tracker.record(stage, "failed", f"Workflow stopped: {exc}")
