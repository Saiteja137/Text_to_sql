"""Bounded LangGraph execution of a validated route and its evidence dependencies."""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass, is_dataclass, replace
from functools import cache
from pathlib import Path
from threading import BoundedSemaphore
from typing import TypeVar, TypedDict

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import TypeAdapter

from ..agents import contracts
from ..agents.contracts import (
    AgentError, AgentStatus, DocumentChunk, GroundedAnswerOutput, MultiAgentState, RagAgentInput, RagAgentOutput,
    Route, RouteDependency, SqlAgentInput, SqlAgentOutput, SqlEvidence,
)
from ..agents.execution_budget import agent_deadline, check_budget
from ..agents.groq_client import GroqClientError
from ..validation.guardrails import guard_agent_message, guard_document_chunk

logger = logging.getLogger(__name__)
T = TypeVar("T")
MAX_ACTIVE_AGENT_CALLS = 16
_workers = ThreadPoolExecutor(max_workers=MAX_ACTIVE_AGENT_CALLS, thread_name_prefix="evidence-agent")
_slots = BoundedSemaphore(MAX_ACTIVE_AGENT_CALLS)


class AgentCapacityError(RuntimeError):
    """The process has reached its concurrent agent limit."""


@dataclass(frozen=True)
class WorkflowLimits:
    total: float = 30
    retrieval: float = 16
    answer: float = 10


@dataclass(frozen=True)
class SqlStep:
    output: SqlAgentOutput
    inputs: SqlAgentInput | None = None


@dataclass(frozen=True)
class WorkflowServices:
    sql: Callable[[SqlAgentInput], SqlStep]
    rag: Callable[[RagAgentInput], RagAgentOutput]
    answer: Callable[[MultiAgentState, SqlAgentInput | None], GroundedAnswerOutput]
    documents_current: Callable[[tuple[DocumentChunk, ...], tuple[str, ...]], bool] | None = None


class GraphState(TypedDict, total=False):
    base: MultiAgentState
    expires_at: float
    principals: tuple[str, ...]
    answer_requested: bool
    sql: SqlStep
    rag: RagAgentOutput
    synchronized: MultiAgentState
    answer: GroundedAnswerOutput


@cache
def _contract_adapter(contract: type) -> TypeAdapter:
    return TypeAdapter(contract)


class WorkflowSerializer(JsonPlusSerializer):
    """Restore immutable typed contracts after MessagePack decodes sequences as lists."""

    def loads_typed(self, data: tuple[str, bytes]):
        return self._restore_contracts(super().loads_typed(data))

    @classmethod
    def _restore_contracts(cls, value):
        if is_dataclass(value) and type(value).__module__ in (contracts.__name__, __name__):
            return _contract_adapter(type(value)).validate_python(asdict(value))
        if isinstance(value, dict):
            return {key: cls._restore_contracts(item) for key, item in value.items()}
        if isinstance(value, list):
            return [cls._restore_contracts(item) for item in value]
        return value


def run_bounded(callback: Callable[[], T], seconds: float) -> T:
    if seconds <= 0:
        raise TimeoutError
    if not _slots.acquire(blocking=False):
        raise AgentCapacityError
    deadline = time.monotonic() + seconds

    def invoke() -> T:
        token = agent_deadline.set(deadline)
        try:
            check_budget()
            return callback()
        finally:
            agent_deadline.reset(token)

    try:
        # A SQL lookup runs its own LangGraph without inheriting this graph's config.
        future = _workers.submit(invoke)
    except BaseException:
        _slots.release()
        raise
    future.add_done_callback(lambda _: _slots.release())
    try:
        result = future.result(timeout=max(0, deadline - time.monotonic()))
        if time.monotonic() >= deadline:
            raise TimeoutError
        return result
    except TimeoutError:
        future.cancel()
        raise


def _failure(stage: str, exc: Exception) -> AgentError:
    if isinstance(exc, TimeoutError):
        return AgentError("agent_timeout", f"The {stage} stage exceeded its time budget.", stage)
    if isinstance(exc, AgentCapacityError):
        return AgentError("agent_capacity", f"The {stage} stage is busy. Try again shortly.", stage)
    if isinstance(exc, GroqClientError):
        return AgentError("provider_unavailable", str(exc), stage)
    logger.warning("Agent stage %s failed: %s", stage, type(exc).__name__)
    return AgentError("agent_failed", f"The {stage} stage could not complete.", stage)


def _document_context(output: RagAgentOutput | None) -> tuple[DocumentChunk, ...]:
    return tuple(
        chunk for chunk in (output.chunks if output and output.status is AgentStatus.SUCCEEDED else ())
        if guard_document_chunk(chunk, principals=("agent",))
    )


def _usable_sql(sql: SqlStep | None) -> SqlEvidence | None:
    if sql is None or sql.output.status is not AgentStatus.SUCCEEDED:
        return None
    evidence = sql.output.evidence
    return evidence if evidence and evidence.results.rows and not evidence.results.truncated else None


def _build_graph(services: WorkflowServices, limits: WorkflowLimits):
    def run_stage(state: GraphState, callback: Callable[[], T], *, retrieval: bool = False) -> T:
        remaining = state["expires_at"] - time.time()
        if retrieval and state["answer_requested"]:
            remaining -= min(limits.answer, limits.total / 3)
        return run_bounded(callback, min(limits.retrieval if retrieval else limits.answer, remaining))

    def dispatch(state: GraphState):
        plan = state["base"].routing
        if plan.route is Route.SQL_ONLY:
            return "sql"
        if plan.route is Route.RAG_ONLY:
            return "rag"
        if plan.route is Route.HYBRID:
            if plan.dependency is RouteDependency.SQL_AFTER_RAG:
                return "rag"
            if plan.dependency is RouteDependency.RAG_AFTER_SQL:
                return "sql"
            return ["sql", "rag"]
        return END

    def sql_node(state: GraphState) -> dict:
        base = state["base"]
        plan = base.routing
        safe_question = guard_agent_message(plan.sql_question, fallback=base.request.original_question)
        request = replace(base.request, rewritten_question=safe_question)
        documents = _document_context(state.get("rag")) if plan.dependency is RouteDependency.SQL_AFTER_RAG else ()
        try:
            result = run_stage(state, lambda: services.sql(SqlAgentInput(
                request=request, document_context=documents,
            )), retrieval=True)
        except Exception as exc:
            result = SqlStep(SqlAgentOutput(
                request_id=request.request_id, status=AgentStatus.FAILED, errors=(_failure("sql", exc),),
            ))
        return {"sql": result}

    def rag_node(state: GraphState) -> dict:
        base = state["base"]
        plan = base.routing
        safe_question = guard_agent_message(plan.rag_question, fallback=base.request.original_question)
        request = replace(base.request, rewritten_question=safe_question)
        evidence = _usable_sql(state.get("sql")) if plan.dependency is RouteDependency.RAG_AFTER_SQL else None
        try:
            result = run_stage(state, lambda: services.rag(RagAgentInput(
                request=request, principals=tuple(state["principals"]), sql_context=evidence,
            )), retrieval=True)
        except Exception as exc:
            result = RagAgentOutput(
                request_id=request.request_id, status=AgentStatus.FAILED, errors=(_failure("rag", exc),),
            )
        return {"rag": result}

    def after_sql(state: GraphState) -> str:
        if state["base"].routing.dependency is RouteDependency.RAG_AFTER_SQL and _usable_sql(state["sql"]):
            return "rag"
        return "synchronize"

    def after_rag(state: GraphState) -> str:
        if state["base"].routing.dependency is RouteDependency.SQL_AFTER_RAG and _document_context(state["rag"]):
            return "sql"
        return "synchronize"

    def synchronize(state: GraphState) -> dict:
        base = state["base"]
        sql, rag = state.get("sql"), state.get("rag")
        if sql is not None:
            base = base.merge(sql.output)
            if sql.inputs is not None:
                base = replace(base, request=replace(base.request, context=sql.inputs.request.context))
        if rag is not None:
            base = base.merge(rag)
        if base.routing.route is Route.HYBRID and (sql is None or rag is None):
            base = replace(base, workflow_errors=(AgentError(
                "prerequisite_unavailable", "The dependent lookup was skipped because its source was unavailable.", "synchronize",
            ),))
        return {"synchronized": base}

    def after_sync(state: GraphState) -> str:
        base = state["synchronized"]
        has_sql = base.sql is not None and base.sql.status is AgentStatus.SUCCEEDED and base.sql.evidence is not None
        if state["answer_requested"] and (has_sql or _document_context(base.rag)):
            return "answer"
        return END

    def answer_node(state: GraphState) -> dict:
        base = state["synchronized"]
        sql = state.get("sql")
        try:
            answer = run_stage(state, lambda: services.answer(base, sql.inputs if sql else None))
        except Exception as exc:
            answer = GroundedAnswerOutput(
                request_id=base.request.request_id, status=AgentStatus.FAILED, errors=(_failure("answer", exc),),
            )
        return {"answer": answer}

    graph = StateGraph(GraphState)
    graph.add_node("sql", sql_node)
    graph.add_node("rag", rag_node)
    graph.add_node("synchronize", synchronize)
    graph.add_node("answer", answer_node)
    graph.add_conditional_edges(START, dispatch, ["sql", "rag", END])
    graph.add_conditional_edges("sql", after_sql, ["rag", "synchronize"])
    graph.add_conditional_edges("rag", after_rag, ["sql", "synchronize"])
    graph.add_conditional_edges("synchronize", after_sync, ["answer", END])
    graph.add_edge("answer", END)
    return graph


def execute_agent_workflow(
    state: MultiAgentState, *, services: WorkflowServices, checkpoint_path: Path,
    principals: tuple[str, ...] = (), answer_requested: bool = True,
    limits: WorkflowLimits = WorkflowLimits(), expires_at: float | None = None, resume: bool = False,
    resume_if_exists: bool = False,
) -> MultiAgentState:
    """Run or resume a server-owned turn using its persisted graph transitions."""
    if state.routing is None:
        raise ValueError("A validated route is required before execution.")
    if min(limits.total, limits.retrieval, limits.answer) <= 0:
        raise ValueError("Workflow time budgets must be positive.")
    if state.routing.route is Route.HYBRID and not (
        state.routing.sql_question and state.routing.rag_question and state.routing.dependency
    ):
        raise ValueError("A hybrid route requires two subquestions and an execution order.")
    scope = tuple(sorted(set(principals)))
    serializer = WorkflowSerializer(allowed_msgpack_modules=[
        (contracts.__name__, name) for name, value in vars(contracts).items()
        if isinstance(value, type) and value.__module__ == contracts.__name__
    ] + [(__name__, "SqlStep")])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(checkpoint_path, check_same_thread=False)) as connection:
        graph = _build_graph(services, limits).compile(checkpointer=SqliteSaver(connection, serde=serializer))
        config = {"configurable": {"thread_id": state.request.request_id}, "recursion_limit": 8, "max_concurrency": 2}
        prior = graph.get_state(config)
        if prior.values:
            if (not resume and not resume_if_exists) or prior.values.get("base") != state or tuple(prior.values.get("principals", ())) != scope:
                raise ValueError("The checkpoint already exists or belongs to another request or access scope.")
            if prior.values.get("answer_requested") != answer_requested:
                raise ValueError("The checkpoint uses a different answer mode.")
            saved_rag = prior.values.get("rag")
            if saved_rag and saved_rag.chunks and (
                services.documents_current is None or not services.documents_current(saved_rag.chunks, scope)
            ):
                raise ValueError("The checkpoint's documents are no longer verified for this access scope.")
            result = graph.invoke(None, config, durability="sync") if prior.next else prior.values
        elif resume:
            raise ValueError("No checkpoint was found for the requested turn.")
        else:
            result = graph.invoke(GraphState(
                base=state, principals=scope, answer_requested=answer_requested,
                expires_at=min(expires_at, time.time() + limits.total) if expires_at else time.time() + limits.total,
            ), config, durability="sync")
    final = result.get("synchronized", state)
    return final.merge(result["answer"]) if "answer" in result else final
