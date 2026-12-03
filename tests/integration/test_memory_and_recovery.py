from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.agents.chat_context import utf8_size
from src.app import create_app
from src.observability.tracking import TrackingAgent, create_tracking_run
from src.retrieval.documents.ingest import DocumentIngestor
from src.storage.conversations import create_session, get_conversation_summary, initialize_conversations
from src.storage.document_index import DocumentIndex
from src.storage.memory import prune_expired_memory, recent_turns
from src.workflows.memory_retrieval import retrieve_memory
from tests.integration.test_rag_agent import CorpusEmbedder
from tests.support import DatabaseTestCase, FakeGroq, auth_headers, auth_settings


class MemoryAndRecoveryTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.grants = {
            "user-a": {"role": "data_admin"},
            "user-b": {"role": "data_admin"},
        }
        self.settings = {
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "DOCUMENT_INDEX_PATH": self.root / "documents.db",
            "MEMORY_RETENTION_DAYS": 30,
            **auth_settings(self.grants),
        }

    def test_multi_turn_document_and_sql_memory_with_fresh_retrieval(self) -> None:
        doc_dir = self.root / "docs"
        doc_dir.mkdir()
        (doc_dir / "leave.md").write_text("# Leave Policy\n\nArtificial Intelligence staff receive 15 leave days.", encoding="utf-8")
        embedder = CorpusEmbedder()
        DocumentIngestor(DocumentIndex(self.root / "documents.db"), embedder).ingest_directory(
            doc_dir, source_id="corp", permissions_by_path={"leave.md": ["audience:chat"]},
        )
        provider = FakeGroq(["SELECT COUNT(*) FROM employees WHERE department_id = 1"])
        provider.select_answer_evidence = Mock(return_value=json.dumps({
            "document_ids": ["D1"], "possible_conflicts": [],
        }))
        app = create_app(self.settings)
        with (
            patch("src.workflows.query_pipeline.GroqClient", return_value=provider),
            patch("src.workflows.query_pipeline._document_embedder", return_value=embedder),
            TestClient(app, headers={"X-Workspace-Id": "a" * 32, **auth_headers("user-a")}) as web,
        ):
            session = web.post("/api/sessions").json()["session_id"]

            r1 = web.post("/api/query", json={"session_id": session, "question": "What is the leave policy?"}).json()["run_id"]
            web.get(f"/api/runs/{r1}/events")
            rag_run = web.get(f"/api/runs/{r1}").json()
            self.assertEqual(rag_run["status"], "completed")

            # Follow-up question referencing the prior document turn must still execute fresh SQL.
            r2 = web.post(
                "/api/query",
                json={"session_id": session, "question": "How many employees are in that department?"},
            ).json()["run_id"]
            web.get(f"/api/runs/{r2}/events")
            sql_run = web.get(f"/api/runs/{r2}").json()
            self.assertEqual(sql_run["results"]["rows"], [[3]])
            history = json.loads(provider.requests[-1][4])
            self.assertEqual(history[0]["question"], "What is the leave policy?")
            self.assertTrue(history[0]["reference_only"])
            self.assertIn("15 leave days", history[0]["answer_summary"])

    def test_conversation_summarization_and_retention(self) -> None:
        initialize_conversations(self.state_path)
        session = create_session(self.state_path, "scope-a:ws")["session_id"]
        for i in range(6):
            rid = f"run-{i}"
            create_tracking_run(self.state_path, rid, conversation=(session, "scope-a:ws", f"Count students for year {2020 + i}"))
            TrackingAgent(self.state_path, rid).record(
                "response", "completed", "Done", metadata={"sql": f"SELECT COUNT(*) FROM students WHERE enrollment_year = {2020 + i}"},
            )
        # Tight token budget forces earlier turns into a persisted conversation summary.
        memory = retrieve_memory(
            self.state_path, "scope-a:ws", session, "current", "What about 2025?",
            max_tokens=550, count_tokens=utf8_size, retention_seconds=30 * 86400,
        )
        self.assertTrue(memory.summary)
        self.assertIn("historical reference only", memory.summary.lower())
        saved_summary = get_conversation_summary(self.state_path, "scope-a:ws", session)
        self.assertEqual(saved_summary, memory.summary)
        # User B's workspace cannot see User A's summary.
        self.assertIsNone(get_conversation_summary(self.state_path, "scope-b:ws", session))

        # Retention filtering and pruning.
        with closing(sqlite3.connect(self.state_path)) as db, db:
            db.execute("UPDATE workflow_runs SET created_at = ?", (100.0,))
            db.execute("UPDATE chat_sessions SET updated_at = ?", (100.0,))
        with closing(recent_turns(self.state_path, "scope-a:ws", session, "current", retention_seconds=60, now=500.0)) as rows:
            self.assertEqual(list(rows), [])
        pruned = prune_expired_memory(self.state_path, retention_seconds=60, now=500.0)
        self.assertEqual(pruned, 1)

    def test_idempotency_key_and_restart_retry_recovery(self) -> None:
        app = create_app(self.settings)
        client = FakeGroq(["SELECT COUNT(*) FROM employees", "SELECT COUNT(*) FROM employees"])
        a_headers = {"X-Workspace-Id": "a" * 32, **auth_headers("user-a")}
        b_headers = {"X-Workspace-Id": "a" * 32, **auth_headers("user-b")}
        with patch("src.workflows.query_pipeline.GroqClient", return_value=client), TestClient(app) as web:
            session = web.post("/api/sessions", headers=a_headers).json()["session_id"]

            first = web.post(
                "/api/query",
                headers={**a_headers, "Idempotency-Key": "req-123"},
                json={"session_id": session, "question": "Count employees"},
            )
            self.assertEqual(first.status_code, 202)
            run_id = first.json()["run_id"]
            web.get(f"/api/runs/{run_id}/events", headers=a_headers)

            # Duplicate submission with same key & payload returns same run_id without calling LLM.
            duplicate = web.post(
                "/api/query",
                headers={**a_headers, "Idempotency-Key": "req-123"},
                json={"session_id": session, "question": "Count employees"},
            )
            self.assertEqual(duplicate.status_code, 202)
            self.assertEqual(duplicate.json()["run_id"], run_id)
            self.assertEqual(client.call_count, 1)

            # Reusing same Idempotency-Key for a different question returns 409 Conflict.
            conflict = web.post(
                "/api/query",
                headers={**a_headers, "Idempotency-Key": "req-123"},
                json={"session_id": session, "question": "Count students"},
            )
            self.assertEqual(conflict.status_code, 409)

            # Simulate an orphaned running workflow left behind before a server restart.
            orphan_run = web.post(
                "/api/query",
                headers=a_headers,
                json={"session_id": session, "question": "Count employees"},
            ).json()["run_id"]
            web.get(f"/api/runs/{orphan_run}/events", headers=a_headers)
            with closing(sqlite3.connect(self.state_path)) as db, db:
                db.execute("UPDATE workflow_runs SET status = 'running', answer = NULL WHERE run_id = ?", (orphan_run,))

        # New app startup recovers orphaned running workflows to failed/retryable.
        restarted = create_app(self.settings)
        client2 = FakeGroq(["SELECT COUNT(*) FROM employees"])
        with patch("src.workflows.query_pipeline.GroqClient", return_value=client2), TestClient(restarted) as web:
            recovered_state = web.get(f"/api/runs/{orphan_run}", headers=a_headers).json()
            self.assertEqual(recovered_state["status"], "failed")
            self.assertIn("server restart", recovered_state["error"])

            # User B cannot retry User A's run.
            self.assertEqual(web.post(f"/api/runs/{orphan_run}/retry", headers=b_headers).status_code, 404)

            # User A retries safely without duplicating chat_turns.
            retried = web.post(f"/api/runs/{orphan_run}/retry", headers=a_headers)
            self.assertEqual(retried.status_code, 202)
            web.get(f"/api/runs/{orphan_run}/events", headers=a_headers)
            final = web.get(f"/api/runs/{orphan_run}", headers=a_headers).json()
            self.assertEqual(final["status"], "completed")
            self.assertEqual(final["results"]["rows"], [[10]])
            convo = web.get(f"/api/sessions/{session}", headers=a_headers).json()
            self.assertEqual(len(convo["turns"]), 2)
