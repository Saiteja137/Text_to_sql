"""Immutable request, evidence, and outcome contracts shared by the three agents."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from enum import Enum
from typing import Literal, TypedDict


class Intent(str, Enum):
    SQL = "sql"
    RAG = "rag"
    BOTH = "both"
    CONVERSATIONAL = "conversational"
    CLARIFICATION = "clarification"
    OUT_OF_SCOPE = "out_of_scope"


class Route(str, Enum):
    SQL_ONLY = "SQL_ONLY"
    RAG_ONLY = "RAG_ONLY"
    HYBRID = "HYBRID"
    GENERAL = "GENERAL"
    CLARIFICATION = "CLARIFICATION"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class RouteDependency(str, Enum):
    INDEPENDENT = "INDEPENDENT"
    SQL_AFTER_RAG = "SQL_AFTER_RAG"
    RAG_AFTER_SQL = "RAG_AFTER_SQL"


@dataclass(frozen=True)
class RoutingDecision:
    route: Route
    confidence: float | None
    method: Literal["rules", "llm", "fallback"]
    reason: str
    sql_question: str | None = None
    rag_question: str | None = None
    dependency: RouteDependency | None = None
    clarification: str | None = None

    @property
    def intent(self) -> Intent:
        return {
            Route.SQL_ONLY: Intent.SQL, Route.RAG_ONLY: Intent.RAG, Route.HYBRID: Intent.BOTH,
            Route.GENERAL: Intent.CONVERSATIONAL, Route.CLARIFICATION: Intent.CLARIFICATION,
            Route.OUT_OF_SCOPE: Intent.OUT_OF_SCOPE,
        }[self.route]


class AgentStatus(str, Enum):
    NOT_RUN = "not_run"
    SUCCEEDED = "succeeded"
    NO_EVIDENCE = "no_evidence"
    FAILED = "failed"


@dataclass(frozen=True)
class UserIdentity:
    workspace_id: str | None
    user_id: str | None = None
    scope: str | None = None
    role: str | None = None
    department_ids: tuple[int, ...] = ()
    principals: tuple[str, ...] = ()

    @property
    def memory_scope(self) -> str | None:
        if self.scope and self.workspace_id:
            return f"{self.scope}:{self.workspace_id}"
        return self.scope or self.workspace_id


@dataclass(frozen=True)
class ContextTurn:
    question: str
    sql: str | None = None
    answer_summary: str | None = None


@dataclass(frozen=True)
class CachedQuestionHint:
    question: str
    shared_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class ConversationContext:
    history: tuple[ContextTurn, ...] = ()
    examples: tuple[ContextTurn, ...] = ()
    cached_question: CachedQuestionHint | None = None
    summary: str = ""

    @classmethod
    def from_memory(cls, history: str, examples: str, question_hint: str, summary: str = "") -> ConversationContext:
        def turns(text: str) -> tuple[ContextTurn, ...]:
            return tuple(
                ContextTurn(item["question"], item.get("sql"), item.get("answer_summary"))
                for item in json.loads(text or "[]")
            )

        hint = json.loads(question_hint) if question_hint else None
        return cls(
            history=turns(history),
            examples=turns(examples),
            cached_question=CachedQuestionHint(hint["question"], tuple(hint["shared_terms"])) if hint else None,
            summary=summary,
        )

    @staticmethod
    def turns_json(turns: tuple[ContextTurn, ...]) -> str:
        if not turns:
            return ""
        items = []
        for turn in turns:
            entry: dict[str, object] = {"question": turn.question, "sql": turn.sql}
            if turn.sql is None and turn.answer_summary:
                entry["answer_summary"] = turn.answer_summary
                entry["reference_only"] = True
            items.append(entry)
        return json.dumps(items)

    def hint_json(self) -> str:
        hint = self.cached_question
        return json.dumps({"question": hint.question, "shared_terms": hint.shared_terms}) if hint else ""


@dataclass(frozen=True)
class AgentRequest:
    request_id: str
    identity: UserIdentity
    session_id: str | None
    original_question: str
    intent: Intent
    context: ConversationContext = ConversationContext()
    rewritten_question: str | None = None

    @property
    def question(self) -> str:
        return self.original_question if self.rewritten_question is None else self.rewritten_question


SqlValue = str | int | float | None


class SqlResultsPayload(TypedDict):
    columns: list[str]
    rows: list[list[SqlValue]]
    truncated: bool


@dataclass(frozen=True)
class SqlResults:
    columns: tuple[str, ...]
    rows: tuple[tuple[SqlValue, ...], ...]
    truncated: bool

    @classmethod
    def from_payload(cls, payload: SqlResultsPayload) -> SqlResults:
        return cls(tuple(payload["columns"]), tuple(tuple(row) for row in payload["rows"]), payload["truncated"])

    def to_payload(self) -> SqlResultsPayload:
        return {"columns": list(self.columns), "rows": [list(row) for row in self.rows], "truncated": self.truncated}


@dataclass(frozen=True)
class SqlTableSource:
    table: str
    columns: tuple[str, ...]


@dataclass(frozen=True)
class SqlSourceMetadata:
    database: str
    dialect: Literal["sqlite"]
    executed_at: str
    tables: tuple[SqlTableSource, ...]
    bound_parameter_count: int


@dataclass(frozen=True)
class SqlEvidence:
    evidence_id: str
    query: str
    results: SqlResults
    source: SqlSourceMetadata | None = None


@dataclass(frozen=True)
class RetrievalScores:
    cosine: float | None
    keyword_rank: int | None
    hybrid: float
    rerank: float


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    document_version: str
    title: str
    locator: str
    text: str
    source_id: str | None = None
    relative_path: str | None = None
    page_number: int | None = None
    section: str | None = None
    ingested_at: str | None = None
    scores: RetrievalScores | None = None


@dataclass(frozen=True)
class Citation:
    source: Literal["sql", "document"]
    evidence_id: str
    label: str
    reference: str | None = None
    document_id: str | None = None
    document_version: str | None = None
    page_number: int | None = None
    section: str | None = None
    executed_at: str | None = None


class AnswerCoverage(str, Enum):
    SUPPORTED = "supported"
    PARTIAL = "partial"
    EMPTY = "empty"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True)
class GroundedSection:
    source: Literal["sql", "document"]
    text: str
    citation: Citation


@dataclass(frozen=True)
class EvidenceConflict:
    first: Citation
    second: Citation


@dataclass(frozen=True)
class FinalResponse:
    text: str
    citations: tuple[Citation, ...] = ()
    sections: tuple[GroundedSection, ...] = ()
    coverage: AnswerCoverage | None = None
    missing_sources: tuple[Literal["sql", "document"], ...] = ()
    possible_conflicts: tuple[EvidenceConflict, ...] = ()


@dataclass(frozen=True)
class AgentError:
    code: str
    message: str
    stage: str


@dataclass(frozen=True)
class SqlAgentInput:
    request: AgentRequest
    cache_scope: str = ""
    cache_ttl_seconds: int = 0
    cache_question: str | None = None
    equivalent_questions: tuple[str, ...] = ()
    document_context: tuple[DocumentChunk, ...] = ()


@dataclass(frozen=True)
class DocumentFilters:
    source_id: str | None = None
    document_id: str | None = None
    relative_path: str | None = None
    page_number: int | None = None
    section: str | None = None
    document_version: int | None = None


@dataclass(frozen=True)
class RagAgentInput:
    request: AgentRequest
    # Resolved by the trusted caller, never inferred from request text or a browser workspace ID.
    principals: tuple[str, ...] = ()
    filters: DocumentFilters = DocumentFilters()
    sql_context: SqlEvidence | None = None


@dataclass(frozen=True, kw_only=True)
class AgentOutcome:
    request_id: str
    status: AgentStatus
    errors: tuple[AgentError, ...] = ()


@dataclass(frozen=True, kw_only=True)
class SqlAgentOutput(AgentOutcome):
    evidence: SqlEvidence | None = None
    schema_identity: str = ""
    attempts: int | None = None


@dataclass(frozen=True, kw_only=True)
class RagAgentOutput(AgentOutcome):
    chunks: tuple[DocumentChunk, ...] = ()
    citations: tuple[Citation, ...] = ()
    context_tokens: int = 0


@dataclass(frozen=True)
class GroundedAnswerInput:
    request: AgentRequest
    sql: SqlAgentOutput | None = None
    rag: RagAgentOutput | None = None


@dataclass(frozen=True, kw_only=True)
class GroundedAnswerOutput(AgentOutcome):
    response: FinalResponse | None = None


AgentUpdate = SqlAgentOutput | RagAgentOutput | GroundedAnswerOutput
AgentName = Literal["sql", "rag", "answer"]


@dataclass(frozen=True)
class MultiAgentState:
    """The orchestrator merges outputs after branches complete; agents get only inputs."""

    request: AgentRequest
    sql: SqlAgentOutput | None = None
    rag: RagAgentOutput | None = None
    answer: GroundedAnswerOutput | None = None
    local_response: FinalResponse | None = None
    workflow_errors: tuple[AgentError, ...] = ()
    routing: RoutingDecision | None = None

    def merge(self, *updates: AgentUpdate) -> MultiAgentState:
        sql, rag, answer = self.sql, self.rag, self.answer
        for update in updates:
            if update.request_id != self.request.request_id:
                raise ValueError("Agent output belongs to a different request.")
            if isinstance(update, SqlAgentOutput):
                if sql is not None:
                    raise ValueError("SQL Agent already returned an output.")
                sql = update
            elif isinstance(update, RagAgentOutput):
                if rag is not None:
                    raise ValueError("RAG Agent already returned an output.")
                rag = update
            else:
                if answer is not None:
                    raise ValueError("Grounded Answer Agent already returned an output.")
                answer = update
        return replace(self, sql=sql, rag=rag, answer=answer)

    def answer_input(self) -> GroundedAnswerInput:
        return GroundedAnswerInput(request=self.request, sql=self.sql, rag=self.rag)

    @property
    def agent_statuses(self) -> dict[AgentName, AgentStatus]:
        return {
            "sql": self.sql.status if self.sql else AgentStatus.NOT_RUN,
            "rag": self.rag.status if self.rag else AgentStatus.NOT_RUN,
            "answer": self.answer.status if self.answer else AgentStatus.NOT_RUN,
        }

    @property
    def final_response(self) -> FinalResponse | None:
        return self.answer.response if self.answer and self.answer.response is not None else self.local_response
