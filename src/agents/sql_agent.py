"""Run SQL retrieval independently of chat and return structured evidence."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from ..config.cache_policy import DEFAULT_CACHE_POLICY
from ..config.guardrail_policy import DEFAULT_GUARDRAIL_POLICY
from ..config.settings import Settings, load_settings
from ..config.sql_policy import COLLEGE_SQL_POLICY
from ..observability.metrics import metrics
from ..observability.tracking import TrackingAgent, discard_progress
from ..prompts import SQL_PROMPT_REVISION
from ..storage.database import execute_select
from ..storage.query_cache import initialize_query_cache
from ..validation.guardrails import evaluate_input, guard_document_chunk, guard_sql_results
from ..workflows.langgraph_workflow import GenerationError, UnsupportedQuestion, run_sql_workflow
from .contracts import (
    AgentError, AgentRequest, AgentStatus, Intent, SqlAgentInput, SqlAgentOutput, SqlEvidence, SqlResults, UserIdentity,
)
from .groq_client import GroqClient, GroqClientError, SqlGenerator
from .execution_budget import check_budget, remaining_seconds

logger = logging.getLogger(__name__)


def run_sql_agent(
    inputs: SqlAgentInput, *, settings: Settings, client: SqlGenerator, tracker: TrackingAgent | None = None,
) -> SqlAgentOutput:
    request = inputs.request
    context = request.context
    database_path = Path(settings["DATABASE_PATH"])
    timeout = settings["QUERY_TIMEOUT_SECONDS"]
    policy = settings.get("SQL_ACCESS_POLICY", COLLEGE_SQL_POLICY)
    guardrail_policy = settings.get("GUARDRAIL_POLICY", DEFAULT_GUARDRAIL_POLICY)
    cache_policy = settings.get("CACHE_POLICY", DEFAULT_CACHE_POLICY)
    record = tracker.record if tracker is not None else discard_progress
    input_check = evaluate_input(request.question, policy=guardrail_policy)
    if not input_check.allowed:
        record("guardrail", "failed", input_check.reason or "Input rejected by SQL guardrail.")
        return SqlAgentOutput(
            request_id=request.request_id, status=AgentStatus.FAILED,
            errors=(AgentError(input_check.category or "guardrail_blocked", input_check.reason or "Rejected.", "guardrail"),),
        )
    role = request.identity.role
    if role == "chat_reader" or (role is not None and role not in ("data_admin", "department_analyst")):
        record("authorization", "failed", "SQL access is not permitted for this account.")
        return SqlAgentOutput(
            request_id=request.request_id, status=AgentStatus.FAILED,
            errors=(AgentError("sql_forbidden", "SQL access is not permitted for this account.", "authorization"),),
        )
    if role == "department_analyst":
        if not request.identity.department_ids:
            record("authorization", "failed", "No departments are assigned to this account.")
            return SqlAgentOutput(
                request_id=request.request_id, status=AgentStatus.FAILED,
                errors=(AgentError("sql_forbidden", "No departments are assigned to this account.", "authorization"),),
            )
        policy = policy.for_departments(request.identity.department_ids)
    stage = "workflow"
    attempts = None
    try:
        check_budget()
        remaining = remaining_seconds()
        if remaining is not None:
            timeout = min(timeout, remaining)
        cache_store_path = Path(settings["STATE_DB_PATH"]) if inputs.cache_ttl_seconds > 0 else None
        if tracker is None and cache_store_path is not None:
            initialize_query_cache(cache_store_path)
        sql, attempts, schema_identity = run_sql_workflow(
            question=request.question,
            database_path=str(database_path),
            max_attempts=settings["MAX_GENERATION_ATTEMPTS"],
            query_timeout_seconds=timeout,
            client=client,
            tracker=tracker,
            policy=policy,
            cache_store_path=cache_store_path,
            cache_model=f"{inputs.cache_scope}:{request.identity.scope or ''}:{SQL_PROMPT_REVISION}",
            cache_ttl_seconds=inputs.cache_ttl_seconds,
            cache_version=cache_policy.cache_version,
            schema_cache_ttl_seconds=cache_policy.schema_cache_ttl_seconds,
            cache_question=inputs.cache_question,
            equivalent_questions=inputs.equivalent_questions,
            conversation_history=context.turns_json(context.history),
            memory_examples=context.turns_json(context.examples),
            question_cache_context=context.hint_json(),
            document_context=json.dumps([
                {"title": chunk.title, "locator": chunk.locator, "text": chunk.text}
                for chunk in inputs.document_context
                if guard_document_chunk(chunk, principals=("sql_agent",), policy=guardrail_policy)
            ], ensure_ascii=False) if inputs.document_context else "",
        )
        check_budget()
        remaining = remaining_seconds()
        if remaining is not None:
            timeout = min(timeout, remaining)
        stage = "execution"
        record(
            stage, "running", "Executing the validated query through a read-only connection.",
            attempt=attempts, metadata={"sql": sql},
        )
        execution = execute_select(database_path, sql, timeout, settings["MAX_RESULT_ROWS"], policy=policy)
        safe_results = guard_sql_results(execution.results, policy=guardrail_policy)
        record(
            stage, "completed", "Query executed successfully through a read-only connection.",
            attempt=attempts, metadata={"results": safe_results, "source": asdict(execution.source)},
        )
    except UnsupportedQuestion as exc:
        metrics.inc("sql_operations_total", help_text="SQL agent operations by stage and outcome.", stage="evaluation", outcome="failure", error_type="unsupported_question")
        return SqlAgentOutput(
            request_id=request.request_id, status=AgentStatus.NO_EVIDENCE, attempts=exc.attempts,
            errors=(AgentError("unsupported_question", str(exc), "evaluation"),),
        )
    except GenerationError as exc:
        # The SQL graph has already recorded the terminal error and attempt count.
        metrics.inc("sql_operations_total", help_text="SQL agent operations by stage and outcome.", stage=exc.stage, outcome="failure", error_type="sql_generation_failed")
        return SqlAgentOutput(
            request_id=request.request_id, status=AgentStatus.FAILED, attempts=exc.attempts,
            errors=(AgentError("sql_generation_failed", str(exc), exc.stage),),
        )
    except (GroqClientError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        logger.error("Query workflow failed run_id=%s error=%s", request.request_id, exc)
        record(stage, "failed", f"Workflow stopped: {exc}")
        code = "sql_agent_failed"
        if isinstance(exc, TimeoutError):
            code = "database_timeout"
        elif isinstance(exc, sqlite3.Error):
            error_number = getattr(exc, "sqlite_errorcode", 0) & 0xFF
            code = "database_error"
            if error_number in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_INTERRUPT) or str(exc) in (
                "interrupted", "database is locked", "database table is locked",
            ):
                code = "database_timeout"
            elif error_number == sqlite3.SQLITE_CANTOPEN or str(exc) == "unable to open database file":
                code = "database_unavailable"
        metrics.inc("sql_operations_total", help_text="SQL agent operations by stage and outcome.", stage=stage, outcome="failure", error_type=code)
        return SqlAgentOutput(
            request_id=request.request_id, status=AgentStatus.FAILED, attempts=attempts,
            errors=(AgentError(code, str(exc), stage),),
        )

    metrics.inc("sql_operations_total", help_text="SQL agent operations by stage and outcome.", stage="execution", outcome="success", error_type="none")
    return SqlAgentOutput(
        request_id=request.request_id, status=AgentStatus.SUCCEEDED,
        evidence=SqlEvidence(request.request_id, sql, SqlResults.from_payload(safe_results), execution.source),
        schema_identity=schema_identity, attempts=attempts,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieve read-only SQL evidence without starting the chatbot.")
    parser.add_argument("question")
    args = parser.parse_args()
    settings = load_settings()
    try:
        client = GroqClient(settings["GROQ_API_KEY"], settings["GROQ_MODEL"], settings["GROQ_TIMEOUT_SECONDS"])
    except GroqClientError as exc:
        parser.exit(2, f"{exc}\n")
    request = AgentRequest(uuid4().hex, UserIdentity(None), None, args.question, Intent.SQL)
    output = run_sql_agent(SqlAgentInput(request), settings=settings, client=client)
    print(json.dumps(asdict(output), indent=2))
    return 1 if output.status is AgentStatus.FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
