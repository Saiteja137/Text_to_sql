"""Retrieve authorized company document evidence independently of the chatbot."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

from ..config.guardrail_policy import DEFAULT_GUARDRAIL_POLICY, GuardrailPolicy
from ..config.settings import load_settings
from ..retrieval.documents.embeddings import DocumentEmbedder, LocalDocumentEmbedder
from ..retrieval.documents.ranking import fit_context, prepare_query, rerank
from ..storage.document_index import DocumentIndex
from .contracts import (
    AgentError, AgentRequest, AgentStatus, Citation, DocumentChunk, DocumentFilters, Intent, RagAgentInput,
    RagAgentOutput, UserIdentity,
)
from .execution_budget import check_budget
from ..validation.guardrails import evaluate_input, guard_document_chunk, is_suspicious

logger = logging.getLogger(__name__)
MAX_QUERY_CHARACTERS = 1000
MAX_QUERY_TOKENS = 180


@dataclass(frozen=True)
class RagConfig:
    top_k: int = 6
    candidate_k: int = 24
    context_tokens: int = 900
    min_cosine: float = 0.45

    def __post_init__(self) -> None:
        if not 1 <= self.top_k <= 50 or not self.top_k <= self.candidate_k <= 200:
            raise ValueError("RAG_TOP_K must be between 1 and 50, with RAG_CANDIDATE_K at least as large and at most 200.")
        if not 1 <= self.context_tokens <= 16000 or not 0 <= self.min_cosine <= 1:
            raise ValueError("RAG context size or cosine threshold is out of range.")


def run_rag_agent(
    inputs: RagAgentInput, *, index: DocumentIndex, embedder: DocumentEmbedder, config: RagConfig = RagConfig(),
    policy: GuardrailPolicy = DEFAULT_GUARDRAIL_POLICY,
) -> RagAgentOutput:
    request_id = inputs.request.request_id

    def no_evidence(code: str, message: str) -> RagAgentOutput:
        return RagAgentOutput(
            request_id=request_id, status=AgentStatus.NO_EVIDENCE,
            errors=(AgentError(code, message, "retrieval"),),
        )

    question = inputs.request.question
    input_check = evaluate_input(question, policy=policy)
    if not input_check.allowed:
        return no_evidence(input_check.category or "guardrail_blocked", input_check.reason or "Query rejected.")
    if inputs.sql_context is not None:
        data = inputs.sql_context.results
        if not data.rows or data.truncated or len(data.rows) > 5:
            return no_evidence("insufficient_prerequisite", "The database result is too incomplete or broad for document lookup.")
        facts = [
            f"{column}: {value}" for row in data.rows for column, value in zip(data.columns, row)
            if value is not None and not is_suspicious(str(value)) and not is_suspicious(column)
        ]
        if not facts or len(" ".join(facts)) > 450:
            return no_evidence("insufficient_prerequisite", "The database result could not narrow the document lookup.")
        question = f"{question}\nDatabase facts: {'; '.join(facts)}"
    if len(question) > MAX_QUERY_CHARACTERS:
        return no_evidence("query_too_long", "Shorten the document question and try again.")
    query = prepare_query(question)
    if not query.terms:
        return no_evidence("empty_query", "Provide a specific question about the company documents.")
    if not inputs.principals:
        return no_evidence("no_matches", "No accessible document passages matched the request.")

    try:
        check_budget()
        if len(embedder.token_offsets(query.text)) > MAX_QUERY_TOKENS:
            return no_evidence("query_too_long", "Shorten the document question and try again.")
        vectors = embedder.embed([query.text])
        check_budget()
        if len(vectors) != 1:
            raise ValueError("Embedding model returned an invalid query batch.")
        candidates = index.search_candidates(
            vector=vectors[0], keywords=query.fts_query, embedding_revision=embedder.revision,
            principals=inputs.principals, filters=inputs.filters, limit=config.candidate_k,
        )
        check_budget()
        if not candidates:
            return no_evidence("no_matches", "No accessible document passages matched the request.")
        ranking = rerank(query, candidates, min_cosine=config.min_cosine)
        selected, used = fit_context(
            ranking, top_k=config.top_k, token_budget=config.context_tokens, token_offsets=embedder.token_offsets,
        )
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        logger.error("Document retrieval failed for request %s: %s", request_id, type(exc).__name__)
        return RagAgentOutput(
            request_id=request_id, status=AgentStatus.FAILED,
            errors=(AgentError("retrieval_failed", "The document index or embedding model could not be used.", "retrieval"),),
        )
    if not selected:
        return no_evidence("insufficient_evidence", "No relevant passages fit the retrieval requirements.")

    chunks = []
    citations = []
    for item in selected:
        chunk = item.candidate.chunk
        document, block = chunk.document, chunk.block
        evidence_id = f"{document.document_id}:{chunk.chunk_id}"
        location_parts = []
        if block.page_number is not None:
            location_parts.append(f"page {block.page_number}")
        if block.section:
            location_parts.append(block.section)
        locator = " · ".join(location_parts) or "document"
        candidate_chunk = DocumentChunk(
            evidence_id, document.document_id, str(document.version), document.filename, locator, block.text,
            source_id=document.source_id, relative_path=document.relative_path, page_number=block.page_number,
            section=block.section, ingested_at=document.ingested_at, scores=item.scores,
        )
        if not guard_document_chunk(candidate_chunk, principals=inputs.principals, policy=policy):
            continue
        chunks.append(candidate_chunk)
        citations.append(Citation("document", evidence_id, f"{document.filename} ({locator})"))
    if not chunks:
        return no_evidence("no_matches", "No accessible document passages matched the request.")
    return RagAgentOutput(
        request_id=request_id, status=AgentStatus.SUCCEEDED,
        chunks=tuple(chunks), citations=tuple(citations), context_tokens=used,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieve passages from the company document index.")
    parser.add_argument("question")
    parser.add_argument("--principal", action="append", default=[], help="Trusted local principal. Repeat as needed.")
    parser.add_argument("--source-id")
    parser.add_argument("--document-id")
    parser.add_argument("--path", help="Path relative to the document source.")
    parser.add_argument("--page", type=int)
    parser.add_argument("--section")
    parser.add_argument("--version", type=int)
    args = parser.parse_args()
    request = AgentRequest(uuid4().hex, UserIdentity(None), None, args.question, Intent.RAG)
    try:
        settings = load_settings()
        index_path = Path(settings["DOCUMENT_INDEX_PATH"])
        if not index_path.is_file():
            raise FileNotFoundError("Document index is missing. Run document ingestion first.")
        config = RagConfig(
            settings["RAG_TOP_K"], settings["RAG_CANDIDATE_K"], settings["RAG_CONTEXT_TOKENS"],
            settings["RAG_MIN_COSINE"],
        )
        output = run_rag_agent(
            RagAgentInput(request, tuple(args.principal), DocumentFilters(
                args.source_id, args.document_id, args.path, args.page, args.section, args.version,
            )),
            index=DocumentIndex(index_path),
            embedder=LocalDocumentEmbedder(Path(settings["SEMANTIC_MODEL_PATH"]) / "embedding"),
            config=config,
        )
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        output = RagAgentOutput(
            request_id=request.request_id, status=AgentStatus.FAILED,
            errors=(AgentError("retrieval_setup_failed", str(exc), "retrieval"),),
        )
    print(json.dumps(asdict(output), indent=2))
    return int(output.status is AgentStatus.FAILED)


if __name__ == "__main__":
    raise SystemExit(main())
