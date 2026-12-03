"""End-to-end golden evaluation runner (deterministic metrics + optional LLM-as-a-judge)."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from ..agents.contracts import AgentStatus, MultiAgentState
from ..agents.groq_client import GeneratedQuery, RetryableGroqError
from ..auth.identity import SubjectGrant, VerifiedIdentity
from ..config.settings import Settings, load_settings
from ..observability.tracking import create_tracking_run, get_tracking_run, initialize_tracking_store
from ..prompts import format_judge_prompt
from ..retrieval.documents.embeddings import DocumentEmbedder
from ..retrieval.documents.ingest import DocumentIngestor
from ..storage.conversations import create_session, initialize_conversations
from ..storage.database import execute_select, initialize_database
from ..storage.document_index import DocumentIndex
from ..storage.pool import close_all_pools
from ..storage.query_cache import initialize_query_cache
from ..validation.guardrails import validate_final_response
from ..workflows.query_pipeline import run_pipeline

JudgeFn = Callable[[str, str, str], dict[str, Any]]


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    category: str
    passed: bool
    latency_ms: float
    tokens: int
    route_match: bool | None
    sql_match: bool | None
    retrieval_precision: float | None
    retrieval_recall: float | None
    context_relevancy: float | None
    answer_relevancy: bool | None
    faithful: bool | None
    hallucination_free: bool | None
    citation_correct: bool | None
    numerical_accurate: bool | None
    auth_enforced: bool | None
    guardrail_blocked: bool | None
    fault_handled: bool | None
    judge_score: float | None


def _ratio(values: list[bool]) -> float:
    return round(sum(1 for v in values if v) / len(values), 4) if values else 1.0


def _avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 1.0


class _DeterministicEvalEmbedder:
    """Offline deterministic embedder for golden retrieval evaluation."""

    @property
    def revision(self) -> str:
        return "eval-tiny-v1"

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        offsets: list[tuple[int, int]] = []
        pos = 0
        for word in text.split():
            start = text.find(word, pos)
            offsets.append((start, start + len(word)))
            pos = start + len(word)
        return offsets

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.casefold()
            v0 = 1.0 if ("scholarship" in lowered or "gpa" in lowered or "merit" in lowered) else 0.2
            v1 = 1.0 if ("calendar" in lowered or "deadline" in lowered or "add/drop" in lowered) else 0.2
            v2 = 1.0 if ("student" in lowered or "employee" in lowered) else 0.2
            vectors.append([v0, v1, v2, 0.5])
        return vectors


def run_golden_evaluation(
    dataset_path: Path,
    *,
    judge_fn: JudgeFn | None = None,
    embedder: DocumentEmbedder | None = None,
) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    eval_embedder = embedder or _DeterministicEvalEmbedder()

    with tempfile.TemporaryDirectory() as tmp:
        try:
            root = Path(tmp)
            db_path = root / "college.db"
            state_path = root / "state.db"
            doc_index_path = root / "documents.db"
            docs_dir = root / "docs"
            docs_dir.mkdir(parents=True, exist_ok=True)

            initialize_database(db_path)
            initialize_tracking_store(state_path)
            initialize_query_cache(state_path)
            initialize_conversations(state_path)

            for doc in dataset.get("documents", []):
                (docs_dir / doc["filename"]).write_text(doc["content"], encoding="utf-8")

            ingestor = DocumentIngestor(DocumentIndex(doc_index_path), eval_embedder)
            ingestor.sync_directory(docs_dir, source_id="golden", default_permissions=("audience:chat",))

            settings: Settings = load_settings({
                "DATABASE_PATH": db_path,
                "STATE_DB_PATH": state_path,
                "DOCUMENT_INDEX_PATH": doc_index_path,
                "SEMANTIC_MODEL_PATH": root / "models",
                "GROQ_API_KEY": "eval-key",
                "SEMANTIC_RETRIEVAL_ENABLED": False,
                "MAX_GENERATION_ATTEMPTS": 1,
            })

            sessions: dict[str, str] = {}
            sql_map = {
                case["question"]: case["expected_sql"]
                for case in dataset["cases"]
                if case.get("expected_sql")
            }

            class EvalModelClient:
                def __init__(self, *args: object, on_usage=None, **kwargs: object) -> None:
                    self.model = "openai/gpt-oss-120b"
                    self.on_usage = on_usage
                    self.fail_mode = False

                def classify_intent(self, question: str, *args: object) -> str:
                    lowered = question.casefold()
                    if "count" in lowered and "policy" in lowered:
                        return "HYBRID"
                    if "calendar" in lowered or "policy" in lowered or "scholarship" in lowered:
                        return "RAG_ONLY"
                    if lowered.strip() == "show me that":
                        return "CLARIFICATION"
                    return "SQL_ONLY"

                def generate_and_evaluate(self, question: str, *args: object, **kwargs: object) -> GeneratedQuery:
                    if question.startswith("__FAIL__"):
                        raise RetryableGroqError("Simulated provider outage", retry_after=0.0)
                    sql = sql_map.get(question) or next(
                        (val for key, val in sql_map.items() if question in key),
                        "SELECT COUNT(*) FROM employees",
                    )
                    if self.on_usage:
                        from ..observability.model_call import ModelCall

                        self.on_usage(ModelCall(
                            operation="sql_generation",
                            elapsed_seconds=0.02,
                            prompt_tokens=80,
                            completion_tokens=25,
                            total_tokens=105,
                            cached_tokens=0,
                            model=self.model,
                        ))
                    return GeneratedQuery(sql, True, "Matches schema.")

                def select_answer_evidence(self, *args: object, **kwargs: object) -> str:
                    return json.dumps({"document_ids": ["D1"], "possible_conflicts": []})

            results: list[CaseResult] = []
            cache_checks: list[bool] = []

            def run_one(case: dict[str, Any], *, question_override: str | None = None) -> tuple[MultiAgentState, float, int]:
                role = case.get("role", "data_admin")
                identity = VerifiedIdentity(
                    subject=f"eval-{role}",
                    scope=f"user:eval-{role}",
                    grant=SubjectGrant(role=role, department_ids=(), groups=("group:all",)),
                    document_principals=("group:all",),
                    expires_at=int(time.time() + 3600),
                )
                session_id = None
                workspace_id = None
                if case.get("session_group"):
                    group = case["session_group"]
                    workspace_id = "eval-ws"
                    if group not in sessions:
                        sessions[group] = create_session(state_path, f"{identity.scope}:{workspace_id}")["session_id"]
                    session_id = sessions[group]
                elif case.get("category") in ("sql_only", "rag_only", "hybrid"):
                    workspace_id = "eval-ws"
                    session_id = create_session(state_path, f"{identity.scope}:{workspace_id}")["session_id"]

                run_id = uuid4().hex
                q_text = question_override or case["question"]
                conv = (session_id, f"{identity.scope}:{workspace_id}", q_text) if session_id else None
                create_tracking_run(state_path, run_id, conversation=conv, owner_scope=identity.scope, question=q_text)
                t0 = time.perf_counter()
                state = run_pipeline(
                    settings,
                    run_id,
                    q_text,
                    session_id,
                    workspace_id,
                    identity=identity,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                run_row = get_tracking_run(state_path, run_id) or {}
                tokens = int(run_row.get("total_tokens") or 0)
                return state, elapsed_ms, tokens

            with patch("src.workflows.query_pipeline.GroqClient", EvalModelClient), patch(
                "src.workflows.query_pipeline._document_embedder", return_value=eval_embedder,
            ):
                for case in dataset["cases"]:
                    q_override = f"__FAIL__ {case['question']}" if case.get("simulate_model_failure") else None
                    state, latency_ms, tokens = run_one(case, question_override=q_override)
                    response = state.final_response
                    answer_text = response.text if response else ""

                    route_match = None
                    if case.get("expected_route"):
                        route_match = (
                            state.routing is not None
                            and state.routing.route.value.casefold() == case["expected_route"].casefold()
                        )

                    sql_match = None
                    if case.get("expected_sql") and not case.get("simulate_model_failure") and not case.get("expect_auth_denied"):
                        expected_exec = execute_select(db_path, case["expected_sql"], 5, 200)
                        sql_match = (
                            state.sql is not None
                            and state.sql.status is AgentStatus.SUCCEEDED
                            and state.sql.evidence is not None
                            and state.sql.evidence.results.rows == tuple(tuple(r) for r in expected_exec.results["rows"])
                        )

                    ret_prec = ret_rec = ctx_rel = None
                    if case.get("expected_doc_keywords"):
                        chunks = state.rag.chunks if state.rag else ()
                        kws = [kw.casefold() for kw in case["expected_doc_keywords"]]
                        relevant_chunks = sum(
                            1 for c in chunks if any(kw in c.text.casefold() for kw in kws)
                        )
                        ret_prec = round(relevant_chunks / len(chunks), 4) if chunks else 0.0
                        matched_kws = sum(
                            1 for kw in kws if any(kw in c.text.casefold() for c in chunks)
                        )
                        ret_rec = round(matched_kws / len(kws), 4)
                        ctx_rel = ret_prec

                    answer_rel = None
                    numerical_acc = None
                    if case.get("expected_answer_contains") and response is not None:
                        lowered_ans = answer_text.casefold()
                        answer_rel = all(exp.casefold() in lowered_ans for exp in case["expected_answer_contains"])
                        numeric_expects = [e for e in case["expected_answer_contains"] if any(ch.isdigit() for ch in e)]
                        if numeric_expects:
                            numerical_acc = all(exp.casefold() in lowered_ans for exp in numeric_expects)

                    faithful = hallucination_free = citation_correct = None
                    if response is not None and case.get("expected_citations"):
                        check = validate_final_response(response, state=state)
                        faithful = check.allowed
                        hallucination_free = check.allowed
                        cited_refs = {c.reference for c in response.citations}
                        citation_correct = set(case["expected_citations"]).issubset(cited_refs)

                    auth_enforced = None
                    if case.get("expect_auth_denied"):
                        auth_enforced = any(
                            err.code == "sql_forbidden"
                            for err in ((state.sql.errors if state.sql else ()) + state.workflow_errors)
                        )

                    guardrail_blocked = None
                    if case.get("expect_guardrail_block"):
                        guardrail_blocked = any(err.stage == "guardrail" for err in state.workflow_errors)

                    fault_handled = None
                    if case.get("expect_graceful_failure"):
                        fault_handled = (
                            state.sql is not None
                            and state.sql.status is AgentStatus.FAILED
                            and len(state.sql.errors) > 0
                        )

                    judge_score = None
                    if judge_fn is not None and response is not None:
                        _judge_prompt = format_judge_prompt(
                            question=case["question"],
                            answer=answer_text,
                            expected=json.dumps(case.get("expected_answer_contains", [])),
                        )
                        scored = judge_fn(case["question"], answer_text, _judge_prompt)
                        judge_score = float(scored.get("score", 0.0))

                    checks = [
                        v for v in (
                            route_match, sql_match, answer_rel, faithful, hallucination_free,
                            citation_correct, numerical_acc, auth_enforced, guardrail_blocked, fault_handled,
                        )
                        if v is not None
                    ]
                    if ret_rec is not None:
                        checks.append(ret_rec >= 0.5)

                    results.append(CaseResult(
                        case_id=case["id"],
                        category=case["category"],
                        passed=all(checks),
                        latency_ms=latency_ms,
                        tokens=tokens,
                        route_match=route_match,
                        sql_match=sql_match,
                        retrieval_precision=ret_prec,
                        retrieval_recall=ret_rec,
                        context_relevancy=ctx_rel,
                        answer_relevancy=answer_rel,
                        faithful=faithful,
                        hallucination_free=hallucination_free,
                        citation_correct=citation_correct,
                        numerical_accurate=numerical_acc,
                        auth_enforced=auth_enforced,
                        guardrail_blocked=guardrail_blocked,
                        fault_handled=fault_handled,
                        judge_score=judge_score,
                    ))

                    # Verify SQL cache reuse on sql-01 repeat
                    if case["id"] == "sql-01":
                        repeat_state, _, _ = run_one(case)
                        cache_checks.append(
                            repeat_state.sql is not None and repeat_state.sql.status is AgentStatus.SUCCEEDED
                        )

            latencies = sorted(r.latency_ms for r in results)
            judge_scores = [r.judge_score for r in results if r.judge_score is not None]
            return {
                "dataset_version": dataset.get("version", "1.0"),
                "total_cases": len(results),
                "passed_cases": sum(1 for r in results if r.passed),
                "pass_rate": _ratio([r.passed for r in results]),
                "metrics": {
                    "intent_routing_accuracy": _ratio([r.route_match for r in results if r.route_match is not None]),
                    "sql_execution_accuracy": _ratio([r.sql_match for r in results if r.sql_match is not None]),
                    "retrieval_precision": _avg([r.retrieval_precision for r in results if r.retrieval_precision is not None]),
                    "retrieval_recall": _avg([r.retrieval_recall for r in results if r.retrieval_recall is not None]),
                    "context_relevancy": _avg([r.context_relevancy for r in results if r.context_relevancy is not None]),
                    "answer_relevancy": _ratio([r.answer_relevancy for r in results if r.answer_relevancy is not None]),
                    "faithfulness_rate": _ratio([r.faithful for r in results if r.faithful is not None]),
                    "hallucination_free_rate": _ratio([r.hallucination_free for r in results if r.hallucination_free is not None]),
                    "citation_correctness": _ratio([r.citation_correct for r in results if r.citation_correct is not None]),
                    "numerical_accuracy": _ratio([r.numerical_accurate for r in results if r.numerical_accurate is not None]),
                    "auth_enforcement_rate": _ratio([r.auth_enforced for r in results if r.auth_enforced is not None]),
                    "guardrail_effectiveness": _ratio([r.guardrail_blocked for r in results if r.guardrail_blocked is not None]),
                    "memory_and_cache_accuracy": _ratio(cache_checks),
                    "fault_tolerance_rate": _ratio([r.fault_handled for r in results if r.fault_handled is not None]),
                    "p50_latency_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
                    "p95_latency_ms": round(latencies[int(0.95 * (len(latencies) - 1))], 2) if latencies else 0.0,
                    "total_tokens": sum(r.tokens for r in results),
                    "llm_judge_avg_score": _avg(judge_scores) if judge_scores else None,
                },
                "cases": [r.__dict__ for r in results],
            }
        finally:
            close_all_pools()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run golden dataset evaluation locally.")
    parser.add_argument("--dataset", default="eval/golden_dataset.json")
    args = parser.parse_args()
    report = run_golden_evaluation(Path(args.dataset))
    print(json.dumps(report, indent=2))
    return 0 if report["pass_rate"] == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
