"""Exercise the compiled multi-agent graph through a real SQLite checkpointer."""

from __future__ import annotations

import sqlite3
import tempfile
import threading
import time
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from langgraph.graph import StateGraph

from src.agents.contracts import (
    AgentRequest, AgentStatus, Citation, DocumentChunk, FinalResponse, GroundedAnswerOutput,
    MultiAgentState, RagAgentOutput, Route, RouteDependency, RoutingDecision,
    SqlAgentOutput, SqlEvidence, SqlResults, UserIdentity,
)
from src.workflows.multi_agent_workflow import SqlStep, WorkflowLimits, WorkflowServices, execute_agent_workflow


class MultiAgentWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.path = Path(sandbox.name) / "workflow.db"
        self.evidence = SqlEvidence("turn", "SELECT name FROM departments", SqlResults(("name",), (("Business",),), False))
        self.chunk = DocumentChunk("chunk", "policy", "1", "leave.md", "Paid leave", "Business employees receive paid leave.")
        self.citations = (Citation("document", "chunk", "leave.md"),)
        self.sql = Mock(side_effect=lambda inputs: SqlStep(SqlAgentOutput(
            request_id=inputs.request.request_id, status=AgentStatus.SUCCEEDED, evidence=self.evidence,
        ), inputs))
        self.rag = Mock(side_effect=lambda inputs: RagAgentOutput(
            request_id=inputs.request.request_id, status=AgentStatus.SUCCEEDED, chunks=(self.chunk,), citations=self.citations,
        ))
        self.answer = Mock(side_effect=lambda state, inputs: GroundedAnswerOutput(
            request_id=state.request.request_id, status=AgentStatus.SUCCEEDED,
            response=FinalResponse("Evidence-based answer.", self.citations if state.rag and state.rag.chunks else ()),
        ))
        self.services = WorkflowServices(self.sql, self.rag, self.answer)

    def state(self, route: Route, dependency: RouteDependency | None = None, run_id: str = "turn") -> MultiAgentState:
        decision = RoutingDecision(
            route, 1.0, "rules", "test",
            sql_question="Which department?" if route in (Route.HYBRID, Route.SQL_ONLY) else None,
            rag_question="What is the leave policy?" if route in (Route.HYBRID, Route.RAG_ONLY) else None,
            dependency=dependency,
        )
        return MultiAgentState(
            AgentRequest(run_id, UserIdentity("workspace"), "session", "Original question", decision.intent),
            local_response=FinalResponse("Local reply.") if route in (Route.GENERAL, Route.CLARIFICATION, Route.OUT_OF_SCOPE) else None,
            routing=decision,
        )

    def execute(self, state: MultiAgentState, **options) -> MultiAgentState:
        return execute_agent_workflow(state, services=self.services, checkpoint_path=self.path,
                                      principals=("audience:chat",), **options)

    def test_local_routes_skip_all_agents(self) -> None:
        for route in (Route.GENERAL, Route.CLARIFICATION, Route.OUT_OF_SCOPE):
            with self.subTest(route=route):
                result = self.execute(self.state(route, run_id=route.value))
                self.assertEqual(result.final_response, FinalResponse("Local reply."))
                self.assertEqual(set(result.agent_statuses.values()), {AgentStatus.NOT_RUN})
        self.sql.assert_not_called()
        self.rag.assert_not_called()
        self.answer.assert_not_called()

    def test_sql_only_keeps_evidence_and_skips_rag(self) -> None:
        result = self.execute(self.state(Route.SQL_ONLY))
        self.assertEqual(result.sql.evidence, self.evidence)
        self.assertEqual(result.answer.status, AgentStatus.SUCCEEDED)
        self.assertEqual(self.sql.call_args.args[0].request.question, "Which department?")
        self.rag.assert_not_called()

    def test_evidence_only_mode_skips_answer(self) -> None:
        result = self.execute(self.state(Route.SQL_ONLY), answer_requested=False)
        self.assertEqual(result.sql.evidence, self.evidence)
        self.answer.assert_not_called()
        self.rag.assert_not_called()

    def test_rag_only_keeps_retrieval_scope_and_skips_sql(self) -> None:
        result = self.execute(self.state(Route.RAG_ONLY))
        self.assertEqual(result.rag.chunks, (self.chunk,))
        self.assertEqual(result.final_response.citations, self.citations)
        self.assertEqual(self.rag.call_args.args[0].principals, ("audience:chat",))
        self.sql.assert_not_called()

    def test_independent_hybrid_runs_in_parallel_and_joins_once(self) -> None:
        barrier = threading.Barrier(2, timeout=2)
        sql, rag = self.sql.side_effect, self.rag.side_effect

        def synchronized_lookup(callback, inputs):
            barrier.wait()
            return callback(inputs)

        self.sql.side_effect = lambda inputs: synchronized_lookup(sql, inputs)
        self.rag.side_effect = lambda inputs: synchronized_lookup(rag, inputs)
        result = self.execute(self.state(Route.HYBRID, RouteDependency.INDEPENDENT))
        self.answer.assert_called_once()
        merged = self.answer.call_args.args[0]
        self.assertEqual(merged.request.original_question, "Original question")
        self.assertEqual((merged.sql.evidence, merged.rag.chunks), (self.evidence, (self.chunk,)))
        self.assertEqual(set(result.agent_statuses.values()), {AgentStatus.SUCCEEDED})
        self.assertEqual(self.sql.call_args.args[0].document_context, ())
        self.assertIsNone(self.rag.call_args.args[0].sql_context)

    def test_rag_after_sql_receives_sql_evidence(self) -> None:
        result = self.execute(self.state(Route.HYBRID, RouteDependency.RAG_AFTER_SQL))
        self.assertEqual(self.rag.call_args.args[0].sql_context, self.evidence)
        self.assertEqual(result.answer.status, AgentStatus.SUCCEEDED)

    def test_sql_after_rag_receives_document_evidence(self) -> None:
        result = self.execute(self.state(Route.HYBRID, RouteDependency.SQL_AFTER_RAG))
        self.assertEqual(self.sql.call_args.args[0].document_context, (self.chunk,))
        self.assertEqual(result.answer.status, AgentStatus.SUCCEEDED)

    def test_failed_prerequisite_skips_unanswerable_dependency(self) -> None:
        self.sql.side_effect = OSError("database offline")
        result = self.execute(self.state(Route.HYBRID, RouteDependency.RAG_AFTER_SQL))
        self.assertEqual(result.sql.status, AgentStatus.FAILED)
        self.assertEqual(result.workflow_errors[0].code, "prerequisite_unavailable")
        self.rag.assert_not_called()
        self.answer.assert_not_called()

    def test_missing_documents_skip_dependent_sql(self) -> None:
        self.rag.side_effect = lambda inputs: RagAgentOutput(
            request_id=inputs.request.request_id, status=AgentStatus.NO_EVIDENCE,
        )
        result = self.execute(self.state(Route.HYBRID, RouteDependency.SQL_AFTER_RAG))
        self.assertEqual(result.rag.status, AgentStatus.NO_EVIDENCE)
        self.assertEqual(result.workflow_errors[0].code, "prerequisite_unavailable")
        self.sql.assert_not_called()
        self.answer.assert_not_called()

    def test_failed_independent_rag_preserves_sql_evidence(self) -> None:
        self.rag.side_effect = OSError("retrieval offline")
        result = self.execute(self.state(Route.HYBRID, RouteDependency.INDEPENDENT))
        self.assertEqual(result.rag.status, AgentStatus.FAILED)
        self.assertEqual(result.sql.evidence, self.evidence)
        self.answer.assert_called_once()

    def test_no_usable_evidence_skips_synthesis(self) -> None:
        self.sql.side_effect = OSError("database offline")
        self.rag.side_effect = lambda inputs: RagAgentOutput(
            request_id=inputs.request.request_id, status=AgentStatus.NO_EVIDENCE,
        )
        result = self.execute(self.state(Route.HYBRID, RouteDependency.INDEPENDENT))
        self.assertEqual(result.rag.status, AgentStatus.NO_EVIDENCE)
        self.assertEqual(result.sql.status, AgentStatus.FAILED)
        self.answer.assert_not_called()

    def test_expired_turn_does_not_start_agents(self) -> None:
        result = self.execute(self.state(Route.HYBRID, RouteDependency.INDEPENDENT), expires_at=time.time() - 0.1)
        self.assertEqual(result.sql.errors[0].code, "agent_timeout")
        self.assertEqual(result.rag.errors[0].code, "agent_timeout")
        self.sql.assert_not_called()
        self.rag.assert_not_called()
        self.answer.assert_not_called()

    def test_timed_out_branch_does_not_block_or_replace_available_evidence(self) -> None:
        release = threading.Event()
        worker_finished = threading.Event()
        sql = self.sql.side_effect

        def slow(inputs):
            release.wait(3)
            worker_finished.set()
            return sql(inputs)

        self.sql.side_effect = slow
        try:
            started = time.monotonic()
            result = self.execute(self.state(Route.HYBRID, RouteDependency.INDEPENDENT),
                                  limits=WorkflowLimits(total=1.5, retrieval=0.2, answer=0.5))
            self.assertLess(time.monotonic() - started, 1.5)
            self.assertFalse(worker_finished.is_set())
            self.assertEqual(result.sql.errors[0].code, "agent_timeout")
            self.assertEqual(result.final_response.citations, self.citations)
        finally:
            release.set()
            worker_finished.wait(1)

    def test_answer_failure_preserves_retrieved_evidence(self) -> None:
        self.answer.side_effect = RuntimeError("answer provider offline")
        result = self.execute(self.state(Route.RAG_ONLY))
        self.assertEqual(result.rag.chunks, (self.chunk,))
        self.assertEqual(result.answer.status, AgentStatus.FAILED)
        self.assertIsNone(result.final_response)

    def test_checkpoints_round_trip_state_without_reexecuting_agents(self) -> None:
        state = self.state(Route.SQL_ONLY)
        result = self.execute(state)
        with closing(sqlite3.connect(self.path)) as db:
            snapshots = db.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", ("turn",)).fetchone()[0]
        self.assertGreaterEqual(snapshots, 4)
        self.assertEqual(self.execute(state, resume=True), result)
        self.sql.assert_called_once()
        self.answer.assert_called_once()
        with self.assertRaises(ValueError):
            execute_agent_workflow(state, services=self.services, checkpoint_path=self.path, resume=True)

    def test_checkpoint_rejects_unverified_or_revoked_document_evidence(self) -> None:
        state = self.state(Route.RAG_ONLY)
        result = self.execute(state)
        with self.assertRaises(ValueError):
            self.execute(state, resume=True)
        verify = Mock(return_value=True)
        self.services = replace(self.services, documents_current=verify)
        self.assertEqual(self.execute(state, resume=True), result)
        verify.assert_called_once_with((self.chunk,), ("audience:chat",))
        verify.return_value = False
        with self.assertRaises(ValueError):
            self.execute(state, resume=True)
        self.rag.assert_called_once()

    def test_resume_reuses_completed_parallel_lookups_and_only_runs_pending_steps(self) -> None:
        state = self.state(Route.HYBRID, RouteDependency.INDEPENDENT)
        compile_graph = StateGraph.compile

        def pause_after_lookup(graph, **options):
            return compile_graph(graph, interrupt_after=["sql", "rag"], **options)

        with patch.object(StateGraph, "compile", pause_after_lookup):
            self.execute(state)
        self.sql.assert_called_once()
        self.rag.assert_called_once()
        self.answer.assert_not_called()

        self.services = replace(self.services, documents_current=lambda chunks, scope: True)
        result = self.execute(state, resume=True)
        self.assertEqual(set(result.agent_statuses.values()), {AgentStatus.SUCCEEDED})
        self.sql.assert_called_once()
        self.rag.assert_called_once()
        self.answer.assert_called_once()
