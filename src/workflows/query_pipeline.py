"""Route accepted queries, run the agent graph, and publish the terminal response."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

from ..agents.answer_agent import SqlAnswerCache, run_grounded_answer_agent
from ..agents.contracts import (
    AgentError, AgentRequest, AgentStatus, AnswerCoverage, FinalResponse, GroundedAnswerOutput, Intent, MultiAgentState,
    RagAgentInput, RagAgentOutput, Route, SqlAgentInput, SqlAgentOutput, UserIdentity,
)
from ..agents.groq_client import GroqClient, GroqClientError, RetryableGroqError
from ..agents.model_gateway import ModelGateway
from ..agents.rag_agent import RagConfig, run_rag_agent
from ..agents.sql_agent import run_sql_agent
from ..auth.identity import VerifiedIdentity
from ..auth.quotas import QuotaManager
from ..config.cache_policy import DEFAULT_CACHE_POLICY
from ..config.constants import SHARED_DOCUMENT_PRINCIPAL
from ..config.guardrail_policy import DEFAULT_GUARDRAIL_POLICY, GuardrailPolicy
from ..config.hitl_policy import DEFAULT_HITL_POLICY, HitlPolicy
from ..config.model_policy import DEFAULT_MODEL_POLICY
from ..config.settings import Settings
from ..config.sql_policy import COLLEGE_SQL_POLICY
from ..observability.logging import bind_observability_context, reset_observability_context
from ..observability.metrics import metrics, trace_span
from ..observability.tracking import TrackingAgent, create_escalation
from ..prompts import INSUFFICIENT_EVIDENCE_MESSAGE
from ..retrieval.documents.embeddings import LocalDocumentEmbedder
from ..storage.document_index import DocumentIndex, current_documents_allowed
from ..storage.memory import recent_routing_questions
from ..storage.query_cache import cache_question_context
from ..validation.guardrails import evaluate_input, safe_refusal, validate_final_response
from .intent_router import DEFAULT_CLARIFICATION, route_question
from .memory_retrieval import needs_conversation_context
from .multi_agent_workflow import AgentCapacityError, SqlStep, WorkflowLimits, WorkflowServices, execute_agent_workflow, run_bounded
from .question_intent import COLLEGE_ASSISTANT_SCOPE, EMPLOYEES_BY_DEPARTMENT, conversational_reply, count_intent
from .sql_context import TIME_REFERENCE, prepare_sql_input

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _document_embedder(directory: str) -> LocalDocumentEmbedder:
    return LocalDocumentEmbedder(Path(directory) / "embedding")


def run_pipeline(
    settings: Settings, run_id: str, question: str, session_id: str | None, workspace_id: str | None,
    *, identity: VerifiedIdentity, quota_manager: QuotaManager | None = None, resume_if_exists: bool = False,
    approved_escalation: bool = False,
) -> MultiAgentState:
    state_path = Path(settings["STATE_DB_PATH"])
    ctx_tokens = bind_observability_context(run_id=run_id, user_id=identity.subject)
    try:
        return _run_pipeline_impl(
            settings, run_id, question, session_id, workspace_id,
            identity=identity, quota_manager=quota_manager, resume_if_exists=resume_if_exists,
            approved_escalation=approved_escalation, state_path=state_path,
        )
    finally:
        reset_observability_context(ctx_tokens)


def _run_pipeline_impl(
    settings: Settings, run_id: str, question: str, session_id: str | None, workspace_id: str | None,
    *, identity: VerifiedIdentity, quota_manager: QuotaManager | None = None, resume_if_exists: bool = False,
    approved_escalation: bool = False, state_path: Path,
) -> MultiAgentState:
    tracker = TrackingAgent(state_path, run_id)
    principals = (SHARED_DOCUMENT_PRINCIPAL, *identity.document_principals)
    user_identity = UserIdentity(
        workspace_id=workspace_id,
        user_id=identity.subject,
        scope=identity.scope,
        role=identity.grant.role,
        department_ids=identity.grant.department_ids,
        principals=principals,
    )
    memory_scope = user_identity.memory_scope
    guardrail_policy = settings.get("GUARDRAIL_POLICY", DEFAULT_GUARDRAIL_POLICY)
    hitl_policy = settings.get("HITL_POLICY", DEFAULT_HITL_POLICY)
    state = MultiAgentState(AgentRequest(run_id, user_identity, session_id, question, Intent.SQL))
    with trace_span("guardrail.input", stage="guardrail", run_id=run_id, store_path=state_path):
        input_check = evaluate_input(question, identity=identity, policy=guardrail_policy)
    if not input_check.allowed:
        tracker.record("guardrail", "failed", input_check.reason or "Input rejected by guardrail.", metadata={
            "category": input_check.category,
        })
        return replace(state, workflow_errors=(AgentError(
            input_check.category or "guardrail_blocked", input_check.reason or "Rejected.", "guardrail",
        ),))
    if quota_manager is not None:
        quota_check = quota_manager.check_token_quota(identity.subject)
        if not quota_check.allowed:
            tracker.record("quota", "failed", quota_check.detail or "Token quota exceeded.", metadata={
                "category": quota_check.category,
            })
            return replace(state, workflow_errors=(AgentError(
                quota_check.category or "token_quota", quota_check.detail or "Quota exceeded.", "quota",
            ),))
    client: ModelGateway | None = None
    model_policy = settings.get("MODEL_POLICY", DEFAULT_MODEL_POLICY)
    limits = WorkflowLimits(
        settings.get("WORKFLOW_TIMEOUT_SECONDS", 30), settings.get("WORKFLOW_RETRIEVAL_SECONDS", 16),
        settings.get("WORKFLOW_ANSWER_SECONDS", 10),
    )
    expires_at = time.time() + limits.total
    max_attempts = settings["MAX_GENERATION_ATTEMPTS"]

    def on_model_usage(call) -> None:
        tracker.record_model_call(call)
        if quota_manager is not None:
            quota_manager.record_tokens(identity.subject, call.total_tokens)
        if client is not None:
            client.record_tokens(call.total_tokens)

    def get_client() -> ModelGateway:
        nonlocal client
        if client is None:
            primary = GroqClient(
                settings["GROQ_API_KEY"], settings["GROQ_MODEL"], settings["GROQ_TIMEOUT_SECONDS"],
                on_usage=on_model_usage,
            )
            fast = (
                GroqClient(
                    settings["GROQ_API_KEY"], model_policy.fast_model, settings["GROQ_TIMEOUT_SECONDS"],
                    on_usage=on_model_usage,
                )
                if model_policy.fast_model
                else None
            )
            fallback = (
                GroqClient(
                    settings["GROQ_API_KEY"], model_policy.fallback_model, settings["GROQ_TIMEOUT_SECONDS"],
                    on_usage=on_model_usage,
                )
                if model_policy.fallback_model
                else None
            )
            client = ModelGateway(
                primary=primary,
                fast=fast,
                fallback=fallback,
                policy=model_policy,
                on_provider_rate_limit=(quota_manager.record_provider_rate_limit if quota_manager else None),
            )
        return client

    def classify(text: str, history: tuple[str, ...], tables: tuple[str, ...]) -> str:
        try:
            return run_bounded(lambda: get_client().classify_intent(text, history, tables), min(8, expires_at - time.time()))
        except RetryableGroqError as exc:
            if quota_manager is not None and exc.retry_after is not None:
                quota_manager.record_provider_rate_limit(exc.retry_after)
            raise
        except AgentCapacityError as exc:
            raise GroqClientError("The intent classifier was unavailable.") from exc

    def sql(inputs: SqlAgentInput) -> SqlStep:
        with trace_span("agent.sql", stage="sql_agent", run_id=run_id, store_path=state_path):
            if not identity.can_query_sql:
                tracker.record("authorization", "failed", "SQL access is not permitted for this account.")
                return SqlStep(SqlAgentOutput(
                    request_id=run_id, status=AgentStatus.FAILED,
                    errors=(AgentError("sql_forbidden", "SQL access is not permitted for this account.", "authorization"),),
                ))
            prepared = prepare_sql_input(inputs, settings=settings, tracker=tracker, reusable=inputs.request.intent is Intent.SQL)
            return SqlStep(run_sql_agent(prepared, settings=settings, client=get_client(), tracker=tracker), prepared)

    def rag(inputs: RagAgentInput) -> RagAgentOutput:
        with trace_span("agent.rag", stage="rag_agent", run_id=run_id, store_path=state_path):
            path = Path(settings["DOCUMENT_INDEX_PATH"])
            tracker.record("retrieval", "running", "Searching the documents shared with this chat.")
            if not path.is_file():
                result = RagAgentOutput(
                    request_id=run_id, status=AgentStatus.NO_EVIDENCE,
                    errors=(AgentError("document_index_missing", "There is no document index configured for this chat.", "retrieval"),),
                )
            else:
                result = run_rag_agent(
                    inputs, index=DocumentIndex(path), embedder=_document_embedder(str(settings["SEMANTIC_MODEL_PATH"])),
                    config=RagConfig(settings["RAG_TOP_K"], settings["RAG_CANDIDATE_K"],
                                     settings["RAG_CONTEXT_TOKENS"], settings["RAG_MIN_COSINE"]),
                    policy=guardrail_policy,
                )
            metrics.inc("rag_retrievals_total", help_text="Document retrieval runs by status.", status=result.status.value)
            if result.chunks:
                metrics.inc("rag_retrieved_chunks_total", len(result.chunks), help_text="Total document chunks retrieved by RAG agent.")
                top_score = max(
                    (c.scores.rerank for c in result.chunks if c.scores is not None),
                    default=0.0,
                )
                metrics.observe("rag_top_score", float(top_score), help_text="Top retrieval score from RAG agent.")
            failed = result.status is AgentStatus.FAILED
            tracker.record("retrieval", "failed" if failed else "completed",
                           result.errors[0].message if failed else "Finished searching company documents.", metadata={
                "retrieval_status": result.status.value,
                "citations": [asdict(item) for item in result.citations],
                "document_refs": [[chunk.document_id, chunk.document_version] for chunk in result.chunks],
            })
            return result

    def answer(merged: MultiAgentState, prepared: SqlAgentInput | None) -> GroundedAnswerOutput:
        with trace_span("agent.answer", stage="answer_agent", run_id=run_id, store_path=state_path):
            cache_policy = settings.get("CACHE_POLICY", DEFAULT_CACHE_POLICY)
            is_personalized = (
                identity.grant.role != "data_admin"
                or needs_conversation_context(question)
                or bool(TIME_REFERENCE.search(question))
            )
            can_cache_answer = (not is_personalized) or cache_policy.allow_personalized_answer_cache
            cache = None
            if (merged.request.intent is Intent.SQL and prepared is not None and memory_scope
                    and prepared.cache_ttl_seconds > 0 and can_cache_answer):
                cache = SqlAnswerCache(
                    prepared.cache_scope,
                    prepared.cache_ttl_seconds,
                    prepared.cache_question or question,
                    prepared.equivalent_questions,
                    cache_version=cache_policy.cache_version,
                    allow_semantic=cache_policy.allow_semantic_answer_cache and not is_personalized,
                )
            result = run_grounded_answer_agent(
                merged.answer_input(), client=get_client, tracker=tracker, max_attempts=max_attempts, cache=cache,
                group_employees=count_intent(question) == EMPLOYEES_BY_DEPARTMENT, policy=guardrail_policy,
            )
            if cache and memory_scope and result.status is AgentStatus.SUCCEEDED:
                cache_question_context(state_path, memory_scope, question, cache.ttl)
            return result

    def documents_current(chunks, scope: tuple[str, ...]) -> bool:
        refs = json.dumps([[chunk.document_id, chunk.document_version] for chunk in chunks])
        return current_documents_allowed(Path(settings["DOCUMENT_INDEX_PATH"]), refs, scope)

    stage = "routing"
    try:
        tracker.record(stage, "running", "Determining which evidence sources this question requires.")
        retention_seconds = settings.get("MEMORY_RETENTION_DAYS", 30) * 86400
        history = (
            recent_routing_questions(state_path, memory_scope, session_id, run_id, retention_seconds=retention_seconds)
            if session_id and memory_scope
            else ()
        )
        tables = tuple(table for table, _ in settings.get("SQL_ACCESS_POLICY", COLLEGE_SQL_POLICY).tables)
        with trace_span("routing", stage="routing", run_id=run_id, store_path=state_path):
            decision = route_question(question, history=history, database_tables=tables, classify=classify,
                                      min_confidence=settings.get("ROUTER_MIN_CONFIDENCE", 0.75))
        local = {
            Route.GENERAL: lambda: conversational_reply(question) or COLLEGE_ASSISTANT_SCOPE,
            Route.CLARIFICATION: lambda: decision.clarification or DEFAULT_CLARIFICATION,
            Route.OUT_OF_SCOPE: lambda: COLLEGE_ASSISTANT_SCOPE,
        }.get(decision.route)
        state = replace(
            state, request=replace(state.request, intent=decision.intent), routing=decision,
            local_response=FinalResponse(local()) if local is not None else None,
        )
        tracker.record(stage, "completed", f"Selected {decision.route.value}.", metadata={"routing": asdict(decision)})
        if not approved_escalation and decision.route not in (Route.GENERAL, Route.CLARIFICATION, Route.OUT_OF_SCOPE):
            pre_escalation = hitl_policy.classify_question(question)
            if pre_escalation is not None:
                category, reason = pre_escalation
                create_escalation(
                    state_path,
                    run_id=run_id,
                    owner_scope=identity.scope,
                    category=category,
                    reason=reason,
                    agent_statuses={k: v.value for k, v in state.agent_statuses.items()},
                    evidence={"question": question, "route": decision.route.value},
                    timeout_seconds=hitl_policy.escalation_timeout_seconds,
                    actor=identity.subject,
                )
                return state
        if state.local_response is None:
            stage = "workflow"
            state = execute_agent_workflow(
                state, services=WorkflowServices(sql, rag, answer, documents_current=documents_current),
                checkpoint_path=state_path, principals=principals, limits=limits, expires_at=expires_at,
                answer_requested=session_id is not None or decision.route is not Route.SQL_ONLY,
                resume_if_exists=resume_if_exists,
            )
        return _publish(
            tracker, state, identity=identity, policy=guardrail_policy,
            hitl_policy=hitl_policy, approved_escalation=approved_escalation, state_path=state_path,
        )
    except Exception as exc:
        logger.error("Workflow failed run_id=%s type=%s", run_id, type(exc).__name__)
        if isinstance(exc, RetryableGroqError) and quota_manager is not None and exc.retry_after is not None:
            quota_manager.record_provider_rate_limit(exc.retry_after)
        message = "The workflow could not complete. Try again."
        if isinstance(exc, GroqClientError):
            message = str(exc)
        tracker.record(stage, "failed", message)
        return replace(state, workflow_errors=(AgentError("workflow_failed", message, stage),))


def _publish(
    tracker: TrackingAgent,
    state: MultiAgentState,
    *,
    identity: VerifiedIdentity | None = None,
    policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
    hitl_policy: HitlPolicy = DEFAULT_HITL_POLICY,
    approved_escalation: bool = False,
    state_path: Path | None = None,
) -> MultiAgentState:
    route = state.routing.route
    metadata = {
        "agent_statuses": state.agent_statuses,
        "agent_errors": {
            name: [asdict(error) for error in outcome.errors]
            for name, outcome in (("sql", state.sql), ("rag", state.rag), ("answer", state.answer))
            if outcome is not None and outcome.errors
        },
        "workflow_errors": [asdict(item) for item in state.workflow_errors],
    }
    if state.answer and state.answer.status is AgentStatus.FAILED:
        tracker.record("answer", "failed", state.answer.errors[0].message, metadata=metadata)
        return state
    if hitl_policy.enabled and not approved_escalation and state_path is not None and identity is not None:
        if (hitl_policy.escalate_on_conflicts and state.answer and state.answer.response
                and state.answer.response.possible_conflicts):
            create_escalation(
                state_path,
                run_id=state.request.request_id,
                owner_scope=identity.scope,
                category="conflicting_evidence",
                reason="Unresolved conflicting evidence between retrieved sources requires human review.",
                agent_statuses={k: v.value for k, v in state.agent_statuses.items()},
                evidence={"conflicts": [asdict(c) for c in state.answer.response.possible_conflicts]},
                timeout_seconds=hitl_policy.escalation_timeout_seconds,
                actor=identity.subject,
            )
            return state
        failed_branches = sum(
            1 for outcome in (state.sql, state.rag)
            if outcome is not None and outcome.status is AgentStatus.FAILED
        )
        sql_exhausted = (
            state.sql is not None
            and state.sql.status is AgentStatus.FAILED
            and (state.sql.attempts or 0) >= hitl_policy.failure_threshold
        )
        if hitl_policy.escalate_on_repeated_failures and state.request.session_id is not None and (
            failed_branches >= 2 or (sql_exhausted and state.final_response is None)
        ):
            create_escalation(
                state_path,
                run_id=state.request.request_id,
                owner_scope=identity.scope,
                category="repeated_failure",
                reason="Repeated agent failures require human review before retrying.",
                agent_statuses={k: v.value for k, v in state.agent_statuses.items()},
                evidence=metadata["agent_errors"],
                timeout_seconds=hitl_policy.escalation_timeout_seconds,
                actor=identity.subject,
            )
            return state
    if route is Route.SQL_ONLY and state.sql and state.sql.status is not AgentStatus.SUCCEEDED:
        if state.sql.status is AgentStatus.FAILED or state.request.session_id is None:
            issue = state.sql.errors[0]
            tracker.record(issue.stage, "failed", issue.message, metadata=metadata)
            return state
        state = replace(state, local_response=FinalResponse(COLLEGE_ASSISTANT_SCOPE))
    if route in (Route.RAG_ONLY, Route.HYBRID) and state.final_response is None:
        missing = ("sql", "document") if route is Route.HYBRID else ("document",)
        state = replace(state, local_response=FinalResponse(
            INSUFFICIENT_EVIDENCE_MESSAGE,
            coverage=AnswerCoverage.INSUFFICIENT, missing_sources=missing,
        ))
    response = state.final_response
    if response is not None:
        with trace_span("guardrail.output", stage="guardrail", run_id=state.request.request_id, store_path=state_path):
            output_check = validate_final_response(response, state=state, identity=identity, policy=policy)
        if not output_check.allowed:
            tracker.record("guardrail", "running", "Output guardrail blocked an unsafe or ungrounded response.")
            response = safe_refusal(output_check.category or "guardrail_blocked", output_check.reason)
            state = replace(state, local_response=response)
    tracker.record("response", "running", "Publishing the completed response.")
    tracker.record("response", "completed", "The response is ready.", metadata={
        "answer": response.text if response else None,
        "citations": [asdict(item) for item in response.citations] if response else [],
        "sections": [asdict(item) for item in response.sections] if response else [],
        "coverage": response.coverage if response else None,
        "missing_sources": response.missing_sources if response else (),
        "possible_conflicts": [asdict(item) for item in response.possible_conflicts] if response else [],
        **metadata,
    })
    return state
