from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from unittest import TestCase

from src.agents.contracts import (
    AgentError, AgentRequest, AgentStatus, Citation, ContextTurn, ConversationContext,
    DocumentChunk, FinalResponse, GroundedAnswerOutput, Intent, MultiAgentState,
    RagAgentInput, RagAgentOutput, SqlAgentInput, SqlAgentOutput, SqlEvidence, SqlResults,
    SqlResultsPayload, UserIdentity,
)


class AgentContractTests(TestCase):
    def setUp(self) -> None:
        self.request = AgentRequest(
            request_id="run-1", identity=UserIdentity(workspace_id="workspace"), session_id="session-1",
            original_question="How does that compare to policy?", intent=Intent.BOTH,
            rewritten_question="Compare the AI department count with the staffing policy.",
            context=ConversationContext(history=(ContextTurn("Count AI employees"),)),
        )
        self.state = MultiAgentState(self.request)
        self.sql = SqlAgentOutput(
            request_id="run-1", status=AgentStatus.SUCCEEDED,
            evidence=SqlEvidence("sql-1", "SELECT COUNT(*) FROM employees", SqlResults(("count",), ((3,),), False)),
        )
        self.chunk = DocumentChunk("chunk-1", "policy", "v2", "Staffing policy", "page 3", "At least two staff.")

    def test_independent_agent_outputs_merge_in_any_order(self) -> None:
        def sql_branch(inputs: SqlAgentInput) -> SqlAgentOutput:
            self.assertEqual(inputs.request.question, self.request.rewritten_question)
            return self.sql

        def rag_branch(inputs: RagAgentInput) -> RagAgentOutput:
            self.assertEqual(inputs.request.context.history[0].question, "Count AI employees")
            return RagAgentOutput(
                request_id=inputs.request.request_id, status=AgentStatus.SUCCEEDED, chunks=(self.chunk,),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            sql = pool.submit(sql_branch, SqlAgentInput(self.request, "scope", 0))
            rag = pool.submit(rag_branch, RagAgentInput(self.request))
            merged = self.state.merge(sql.result(), rag.result())
            self.assertEqual(merged, self.state.merge(rag.result(), sql.result()))

        self.assertIsNone(self.state.sql)
        self.assertIsNone(self.state.rag)
        answer_input = merged.answer_input()
        self.assertEqual(answer_input.request.original_question, self.request.original_question)
        self.assertEqual(answer_input.sql, self.sql)
        self.assertEqual(answer_input.rag.chunks, (self.chunk,))
        self.assertEqual(merged.agent_statuses["answer"], AgentStatus.NOT_RUN)
        reply = FinalResponse(
            "The department has three staff, above the minimum of two.",
            (Citation("sql", "sql-1", "Employee count"), Citation("document", "chunk-1", "Staffing policy")),
        )
        completed = merged.merge(GroundedAnswerOutput(
            request_id="run-1", status=AgentStatus.SUCCEEDED, response=reply,
        ))
        self.assertEqual(completed.final_response, reply)
        self.assertEqual(completed.sql, merged.sql)
        self.assertEqual(completed.rag, merged.rag)

    def test_duplicate_and_foreign_updates_cannot_replace_evidence(self) -> None:
        foreign = RagAgentOutput(request_id="another-run", status=AgentStatus.NO_EVIDENCE)
        with self.assertRaisesRegex(ValueError, "different request"):
            self.state.merge(self.sql, foreign)
        with self.assertRaisesRegex(ValueError, "already returned"):
            self.state.merge(self.sql, self.sql)
        with self.assertRaisesRegex(ValueError, "already returned"):
            self.state.merge(self.sql).merge(self.sql)
        self.assertIsNone(self.state.sql)

    def test_failed_branch_preserves_other_branch_status_and_evidence(self) -> None:
        rag = RagAgentOutput(
            request_id="run-1", status=AgentStatus.FAILED,
            errors=(AgentError("retrieval_timeout", "Index did not respond", "retrieval"),),
        )
        state = self.state.merge(rag, self.sql)
        self.assertEqual(state.agent_statuses, {
            "sql": AgentStatus.SUCCEEDED, "rag": AgentStatus.FAILED, "answer": AgentStatus.NOT_RUN,
        })
        self.assertEqual(state.answer_input().sql.evidence.results.rows, ((3,),))
        self.assertEqual(state.answer_input().rag.errors[0].code, "retrieval_timeout")

    def test_sql_payloads_cannot_mutate_shared_evidence(self) -> None:
        payload: SqlResultsPayload = {"columns": ["count"], "rows": [[3]], "truncated": False}
        results = SqlResults.from_payload(payload)
        payload["rows"][0][0] = 9
        results.to_payload()["rows"][0][0] = 7
        self.assertEqual(results.rows, ((3,),))
        with self.assertRaises(FrozenInstanceError):
            setattr(self.request, "rewritten_question", "Different question")
