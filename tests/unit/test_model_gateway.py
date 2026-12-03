from __future__ import annotations

import json
import time
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.agents.groq_client import (
    GeneratedQuery, PermanentModelError, PromptSecurityError, RetryableGroqError,
    retry_delay_with_jitter,
)
from src.agents.model_gateway import (
    CircuitBreaker, CircuitOpenError, ModelGateway, TokenBudgetExceededError,
    reset_circuit_breakers,
)
from src.app import create_app
from src.config.model_policy import ModelPolicy
from src.retrieval.documents.ingest import DocumentIngestor
from src.storage.document_index import DocumentIndex
from src.workflows.intent_router import route_question
from tests.integration.test_rag_agent import CorpusEmbedder
from tests.support import DatabaseTestCase, FakeGroq, auth_headers, auth_settings


class ModelGatewayTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        reset_circuit_breakers()

    def tearDown(self) -> None:
        reset_circuit_breakers()
        super().tearDown()

    def test_task_based_model_selection_and_jitter(self) -> None:
        primary = Mock(model="primary-120b")
        primary.generate_and_evaluate.return_value = GeneratedQuery("SELECT 1", True, "ok")
        fast = Mock(model="fast-20b")
        fast.classify_intent.return_value = '{"route":"SQL_ONLY"}'
        fast.select_answer_evidence.return_value = '{"document_ids":[],"possible_conflicts":[]}'

        gateway = ModelGateway(primary=primary, fast=fast, policy=ModelPolicy(max_retries=0))
        self.assertEqual(gateway.classify_intent("Count", (), ("employees",)), '{"route":"SQL_ONLY"}')
        self.assertEqual(gateway.select_answer_evidence("sys", {}), '{"document_ids":[],"possible_conflicts":[]}')
        self.assertEqual(gateway.generate_and_evaluate("Count", "schema").sql, "SELECT 1")

        fast.classify_intent.assert_called_once()
        fast.select_answer_evidence.assert_called_once()
        primary.generate_and_evaluate.assert_called_once()
        primary.classify_intent.assert_not_called()

        delay = retry_delay_with_jitter(RetryableGroqError("rate", retry_after=0.0), 2, base=1.0, max_wait=10.0)
        self.assertTrue(1.0 <= delay <= 2.0)

    def test_circuit_breaker_fallback_and_permanent_error_differentiation(self) -> None:
        policy = ModelPolicy(
            max_retries=1, base_retry_seconds=0.0, max_retry_wait_seconds=1.0,
            circuit_failure_threshold=2, circuit_recovery_seconds=10.0,
        )
        primary = Mock(model="primary-m")
        primary.generate_and_evaluate.side_effect = RetryableGroqError("503 unavailable")
        fallback = Mock(model="fallback-m")
        fallback.generate_and_evaluate.return_value = GeneratedQuery("SELECT 42", True, "fallback")

        gateway = ModelGateway(primary=primary, fallback=fallback, policy=policy)
        result = gateway.generate_and_evaluate("Count", "schema")
        self.assertEqual(result.sql, "SELECT 42")
        self.assertEqual(primary.generate_and_evaluate.call_count, 2)

        # Primary circuit is now open; next call goes straight to fallback without hitting primary.
        result2 = gateway.generate_and_evaluate("Count", "schema")
        self.assertEqual(result2.sql, "SELECT 42")
        self.assertEqual(primary.generate_and_evaluate.call_count, 2)

        # Without fallback, open circuit fails fast with CircuitOpenError.
        no_fb = ModelGateway(primary=primary, policy=policy)
        with self.assertRaises(CircuitOpenError):
            no_fb.generate_and_evaluate("Count", "schema")

        # Permanent and security errors are never retried and never sent to fallback.
        for exc in (PermanentModelError("401 unauthorized"), PromptSecurityError("injection")):
            perm_primary = Mock(model="perm-m")
            perm_primary.generate_and_evaluate.side_effect = exc
            perm_fallback = Mock(model="perm-fb")
            gw = ModelGateway(primary=perm_primary, fallback=perm_fallback, policy=policy)
            with self.assertRaises(type(exc)):
                gw.generate_and_evaluate("Count", "schema")
            self.assertEqual(perm_primary.generate_and_evaluate.call_count, 1)
            perm_fallback.generate_and_evaluate.assert_not_called()

    def test_circuit_breaker_recovers_after_cooldown_and_token_budget(self) -> None:
        breaker = CircuitBreaker(failure_threshold=1, recovery_seconds=0.05)
        breaker.record_failure()
        self.assertEqual(breaker.state, "open")
        time.sleep(0.06)
        self.assertEqual(breaker.state, "half_open")
        breaker.record_success()
        self.assertEqual(breaker.state, "closed")

        primary = Mock(model="budget-m")
        gw = ModelGateway(primary=primary, policy=ModelPolicy(turn_token_budget=100))
        gw.record_tokens(100)
        with self.assertRaises(TokenBudgetExceededError):
            gw.generate_and_evaluate("Count", "schema")
        primary.generate_and_evaluate.assert_not_called()

    def test_graceful_degradation_on_model_and_database_outages(self) -> None:
        # Classifier outage degrades gracefully to CLARIFICATION.
        decision = route_question(
            "Compare workforce trends",
            database_tables=("employees",),
            classify=Mock(side_effect=CircuitOpenError("circuit open")),
        )
        self.assertEqual(decision.route.value, "CLARIFICATION")

        # Database outage during HYBRID query still delivers partial grounded RAG answer.
        doc_dir = self.root / "docs"
        doc_dir.mkdir()
        (doc_dir / "leave.md").write_text("# Leave\n\nPaid leave is 10 days.", encoding="utf-8")
        embedder = CorpusEmbedder()
        DocumentIngestor(DocumentIndex(self.root / "documents.db"), embedder).ingest_directory(
            doc_dir, source_id="corp", permissions_by_path={"leave.md": ["audience:chat"]},
        )
        provider = FakeGroq([])
        provider.select_answer_evidence = Mock(return_value=json.dumps({
            "document_ids": ["D1"], "possible_conflicts": [],
        }))
        app = create_app({
            "DATABASE_PATH": self.root / "missing_college.db",
            "STATE_DB_PATH": self.state_path,
            "DOCUMENT_INDEX_PATH": self.root / "documents.db",
            **auth_settings({"admin-user": {"role": "data_admin"}}),
        })
        with (
            patch("src.workflows.query_pipeline.GroqClient", return_value=provider),
            patch("src.workflows.query_pipeline._document_embedder", return_value=embedder),
            TestClient(app, headers=auth_headers("admin-user")) as web,
        ):
            run_id = web.post(
                "/api/query",
                json={"question": "How many employees are there; what is the leave policy?"},
            ).json()["run_id"]
            web.get(f"/api/runs/{run_id}/events")
            run = web.get(f"/api/runs/{run_id}").json()
            self.assertEqual(run["status"], "completed")
            self.assertIn("10 days", run["answer"])
            self.assertIn("Missing evidence: database results", run["answer"])
