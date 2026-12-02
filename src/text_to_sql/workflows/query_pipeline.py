"""Run one accepted query from memory retrieval to its final response."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from pathlib import Path

from ..agents.answer_agent import generate_answer
from ..agents.chat_context import context_counter
from ..agents.groq_client import GroqClient, GroqClientError
from ..config.settings import Settings
from ..storage.database import execute_read_only
from ..observability.tracking import TrackingAgent
from .langgraph_workflow import GenerationError, run_sql_workflow
from .memory_retrieval import retrieve_memory

logger = logging.getLogger(__name__)


def run_pipeline(
    settings: Settings, run_id: str, question: str,
    session_id: str | None, workspace_id: str | None,
) -> None:
    state_path = Path(settings["STATE_DB_PATH"])
    tracker = TrackingAgent(state_path, run_id)
    stage = "workflow"
    try:
        recent, examples = "", ""
        cache_model = f"groq:{settings['GROQ_MODEL']}"
        if session_id and workspace_id:
            stage = "memory"
            tracker.record("memory", "running", "Retrieving conversation history and relevant past queries.")
            context_limit = settings["CHAT_CONTEXT_MAX_TOKENS"]
            count_tokens, estimated = context_counter(settings["GROQ_MODEL"])
            memory = retrieve_memory(
                state_path, workspace_id, session_id, run_id, question,
                max_tokens=context_limit, count_tokens=count_tokens,
                semantic_enabled=settings["MEMORY_EMBEDDINGS_ENABLED"],
            )
            recent, examples = memory.history, memory.examples
            context_used = count_tokens(recent) + count_tokens(examples)
            scope = hashlib.sha256(f"{workspace_id}\0{recent}".encode()).hexdigest()
            cache_model = f"{cache_model}:chat:{scope}"
            memory_detail = f"Loaded conversation memory ({memory.mode})." if recent or examples else "No relevant memory found."
            if memory.repeated_question:
                memory_detail += " A previous matching question was found."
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
        sql, attempts, _ = run_sql_workflow(
            question=question,
            database_path=str(settings["DATABASE_PATH"]),
            max_attempts=settings["MAX_GENERATION_ATTEMPTS"],
            query_timeout_seconds=settings["QUERY_TIMEOUT_SECONDS"],
            client=client,
            tracker=tracker,
            cache_store_path=state_path,
            cache_model=cache_model,
            cache_ttl_seconds=settings["QUERY_CACHE_TTL_SECONDS"],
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
            answer = generate_answer(
                client, tracker, question, sql, results, settings["MAX_GENERATION_ATTEMPTS"],
                conversation_history=recent, memory_examples=examples,
            )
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
