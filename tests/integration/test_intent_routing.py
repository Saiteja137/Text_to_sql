from __future__ import annotations

import json
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.app import create_app
from src.retrieval.documents.ingest import DocumentIngestor
from src.storage.document_index import DocumentIndex
from tests.integration.test_rag_agent import CorpusEmbedder
from tests.support import DatabaseTestCase, FakeGroq, auth_headers, auth_settings
from tests.unit.test_intent_router import model_response


class IntentRoutingIntegrationTests(DatabaseTestCase):
    def app(self):
        return create_app({
            "DATABASE_PATH": self.database_path, "STATE_DB_PATH": self.state_path, "GROQ_API_KEY": "routing-test-key",
            "DOCUMENT_INDEX_PATH": self.root / "documents.db", **auth_settings(),
        })

    def test_routes_persist_without_compiling_sql_for_non_sql_requests(self) -> None:
        with (
            patch("src.workflows.query_pipeline.GroqClient") as provider,
            patch("src.workflows.query_pipeline.run_sql_agent") as sql,
            TestClient(self.app(), headers={"X-Workspace-Id": "a" * 32, **auth_headers()}) as web,
        ):
            session = web.post("/api/sessions").json()["session_id"]
            cases = (
                ("Hello", "GENERAL"),
                ("What is the leave policy?", "RAG_ONLY"),
                ("Show me the data", "CLARIFICATION"),
                ("What is the weather?", "OUT_OF_SCOPE"),
            )
            for question, expected in cases:
                with self.subTest(question=question):
                    response = web.post("/api/query", json={"session_id": session, "question": question})
                    self.assertEqual(response.status_code, 202)
                    run_id = response.json()["run_id"]
                    web.get(f"/api/runs/{run_id}/events")
                    result = web.get(f"/api/runs/{run_id}").json()
                    self.assertEqual(result["status"], "completed")
                    route = next(event["metadata"]["routing"] for event in result["events"]
                                 if event["stage"] == "routing" and event["status"] == "completed")
                    self.assertEqual(route["route"], expected)
            sql.assert_not_called()
            self.assertEqual(provider.call_count, 0)

    def test_shared_documents_and_sql_are_joined_with_access_checked_citations(self) -> None:
        document_dir = self.root / "policies"
        document_dir.mkdir()
        (document_dir / "shared.md").write_text("# Leave policy\n\nThere are 10 paid leave days.", encoding="utf-8")
        (document_dir / "private.md").write_text("# Leave policy\n\nConfidential manager leave is 50 days.", encoding="utf-8")
        embedder = CorpusEmbedder()
        DocumentIngestor(DocumentIndex(self.root / "documents.db"), embedder).ingest_directory(
            document_dir, source_id="policies", permissions_by_path={
                "shared.md": ["audience:chat"], "private.md": ["group:managers"],
            },
        )
        provider = FakeGroq(["SELECT COUNT(*) AS employee_count FROM employees", *["SELECT * FROM missing_table"] * 3])
        provider.select_answer_evidence = Mock(return_value=json.dumps({
            "document_ids": ["D1"], "possible_conflicts": [],
        }))
        with (
            patch("src.workflows.query_pipeline.GroqClient", return_value=provider),
            patch("src.workflows.query_pipeline._document_embedder", return_value=embedder),
            TestClient(self.app(), headers={"X-Workspace-Id": "a" * 32, **auth_headers()}) as web,
        ):
            session = web.post("/api/sessions").json()["session_id"]

            def ask(question):
                response = web.post("/api/query", json={"session_id": session, "question": question})
                self.assertEqual(response.status_code, 202)
                run_id = response.json()["run_id"]
                web.get(f"/api/runs/{run_id}/events")
                result = web.get(f"/api/runs/{run_id}").json()
                self.assertEqual(result["status"], "completed")
                self.assertNotIn("private.md", json.dumps(result))
                return result

            document = ask("What is the leave policy?")
            self.assertIsNone(document["results"])
            self.assertEqual(provider.call_count, 0)
            self.assertIn("shared.md", document["answer"])
            hybrid = ask("How many employees are there; what is the leave policy?")
            self.assertEqual(hybrid["results"]["rows"], [[10]])
            self.assertIn("Employee count: 10", hybrid["answer"])
            self.assertIn("There are 10 paid leave days.", hybrid["answer"])
            self.assertEqual(provider.call_count, 1)
            self.assertEqual(
                [item["source"] for item in hybrid["events"][-1]["metadata"]["citations"]], ["sql", "document"],
            )
            partial = ask("How many students are there; what is the leave policy?")
            self.assertIn("Missing evidence: database results.", partial["answer"])
            self.assertEqual(partial["events"][-1]["metadata"]["agent_statuses"], {
                "sql": "failed", "rag": "succeeded", "answer": "succeeded",
            })
            self.assertTrue(any(event["status"] == "branch_failed" for event in partial["events"]))
        for call in provider.select_answer_evidence.call_args_list:
            self.assertNotIn("Confidential manager", json.dumps(call.args[1]))

    def test_ambiguous_questions_use_classifier_and_honor_low_confidence(self) -> None:
        provider = Mock()
        provider.classify_intent.return_value = model_response("SQL_ONLY", confidence=0.3)
        with patch("src.workflows.query_pipeline.GroqClient", return_value=provider), TestClient(self.app(), headers=auth_headers()) as web:
            response = web.post("/api/query", json={"question": "Compare workforce participation"})
            run_id = response.json()["run_id"]
            web.get(f"/api/runs/{run_id}/events")
            result = web.get(f"/api/runs/{run_id}").json()
        provider.classify_intent.assert_called_once()
        provider.generate_and_evaluate.assert_not_called()
        routing = next(event["metadata"]["routing"] for event in result["events"] if "routing" in event["metadata"])
        self.assertEqual((routing["route"], routing["reason"]), ("CLARIFICATION", "low_confidence"))
        self.assertTrue(result["answer"].endswith("?"))
