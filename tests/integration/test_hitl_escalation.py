from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.app import create_app
from src.config.hitl_policy import HitlPolicy
from src.retrieval.documents.ingest import DocumentIngestor
from src.storage.document_index import DocumentIndex
from tests.integration.test_rag_agent import CorpusEmbedder
from tests.support import DatabaseTestCase, FakeGroq, auth_headers, auth_settings


class HitlEscalationTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.grants = {
            "admin-user": {"role": "data_admin"},
            "dept-1-analyst": {"role": "department_analyst", "department_ids": [1]},
        }
        self.settings = {
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "DOCUMENT_INDEX_PATH": self.root / "documents.db",
            "HITL_POLICY": HitlPolicy(escalation_timeout_seconds=60),
            **auth_settings(self.grants),
        }

    def test_safe_informational_request_is_automated_while_compliance_escalates_and_preserves_rls(self) -> None:
        app = create_app(self.settings)
        dept_headers = {"X-Workspace-Id": "a" * 32, **auth_headers("dept-1-analyst")}
        admin_headers = {"X-Workspace-Id": "a" * 32, **auth_headers("admin-user")}
        client = FakeGroq([
            "SELECT COUNT(*) FROM employees",
            "SELECT COUNT(*) FROM employees",
        ])
        with patch("src.workflows.query_pipeline.GroqClient", return_value=client), TestClient(app) as web:
            session = web.post("/api/sessions", headers=dept_headers).json()["session_id"]

            # Low-risk informational query completes automatically without escalation.
            safe_run = web.post(
                "/api/query", headers=dept_headers, json={"session_id": session, "question": "Count employees"},
            ).json()["run_id"]
            web.get(f"/api/runs/{safe_run}/events", headers=dept_headers)
            safe_result = web.get(f"/api/runs/{safe_run}", headers=dept_headers).json()
            self.assertEqual(safe_result["status"], "completed")
            self.assertIsNone(safe_result["escalation"])
            self.assertEqual(safe_result["results"]["rows"], [[3]])

            # Compliance-related query escalates before SQL execution.
            esc_run = web.post(
                "/api/query",
                headers=dept_headers,
                json={"session_id": session, "question": "Count employees for GDPR compliance review"},
            ).json()["run_id"]
            web.get(f"/api/runs/{esc_run}/events", headers=dept_headers)
            paused = web.get(f"/api/runs/{esc_run}", headers=dept_headers).json()
            self.assertEqual(paused["status"], "awaiting_approval")
            self.assertEqual(paused["escalation"]["category"], "compliance")
            self.assertIsNone(paused["answer"])
            self.assertEqual(client.call_count, 1)

            # Another user cannot approve/reject or read audit log for this escalation.
            self.assertEqual(
                web.post(f"/api/runs/{esc_run}/decision", headers=admin_headers, json={"decision": "approve"}).status_code,
                404,
            )
            self.assertEqual(web.get(f"/api/runs/{esc_run}/audit", headers=admin_headers).status_code, 404)

            # Approving resumes execution, still enforcing dept-1 row-level restrictions (3, not 10).
            approved = web.post(
                f"/api/runs/{esc_run}/decision",
                headers=dept_headers,
                json={"decision": "approve", "note": "Verified compliance request"},
            )
            self.assertEqual(approved.status_code, 202)
            web.get(f"/api/runs/{esc_run}/events", headers=dept_headers)
            resumed = web.get(f"/api/runs/{esc_run}", headers=dept_headers).json()
            self.assertEqual(resumed["status"], "completed")
            self.assertEqual(resumed["results"]["rows"], [[3]])
            self.assertEqual(resumed["escalation"]["status"], "approved")

            audit = web.get(f"/api/runs/{esc_run}/audit", headers=dept_headers).json()
            self.assertEqual([entry["action"] for entry in audit], ["escalated", "approved"])

    def test_rejection_and_timeout_prevent_execution_and_record_audit(self) -> None:
        app = create_app(self.settings)
        headers = auth_headers("admin-user")
        with patch("src.workflows.query_pipeline.GroqClient") as provider, TestClient(app) as web:
            r_reject = web.post(
                "/api/query", headers=headers, json={"question": "List employees to terminate"},
            ).json()["run_id"]
            web.get(f"/api/runs/{r_reject}/events", headers=headers)
            res = web.post(
                f"/api/runs/{r_reject}/decision",
                headers=headers,
                json={"decision": "reject", "note": "Disallowed HR action"},
            )
            self.assertEqual(res.status_code, 202)
            self.assertEqual(res.json()["status"], "rejected")
            rejected_run = web.get(f"/api/runs/{r_reject}", headers=headers).json()
            self.assertEqual(rejected_run["status"], "failed")
            self.assertIsNone(rejected_run["answer"])
            self.assertEqual(
                [a["action"] for a in web.get(f"/api/runs/{r_reject}/audit", headers=headers).json()],
                ["escalated", "rejected"],
            )

            r_expire = web.post(
                "/api/query", headers=headers, json={"question": "List employees for disciplinary action"},
            ).json()["run_id"]
            web.get(f"/api/runs/{r_expire}/events", headers=headers)
            with closing(sqlite3.connect(self.state_path)) as db, db:
                db.execute("UPDATE human_escalations SET expires_at = ? WHERE run_id = ?", (time.time() - 10, r_expire))

            expired_resp = web.post(
                f"/api/runs/{r_expire}/decision", headers=headers, json={"decision": "approve"},
            )
            self.assertEqual(expired_resp.status_code, 410)
            expired_run = web.get(f"/api/runs/{r_expire}", headers=headers).json()
            self.assertEqual(expired_run["status"], "failed")
            self.assertIn("timed out", expired_run["error"])
            provider.assert_not_called()

    def test_conflicting_evidence_and_repeated_failures_escalate(self) -> None:
        doc_dir = self.root / "docs"
        doc_dir.mkdir()
        (doc_dir / "headcount.md").write_text("# Staffing\n\nEmployee count: 20.", encoding="utf-8")
        embedder = CorpusEmbedder()
        DocumentIngestor(DocumentIndex(self.root / "documents.db"), embedder).ingest_directory(
            doc_dir, source_id="corp", permissions_by_path={"headcount.md": ["audience:chat"]},
        )
        provider = FakeGroq([
            "SELECT COUNT(*) AS employee_count FROM employees",
            *["SELECT * FROM missing_table"] * 3,
        ])
        provider.select_answer_evidence = Mock(return_value=json.dumps({
            "document_ids": ["D1"],
            "possible_conflicts": [{"first": "S1", "second": "D1"}],
        }))
        app = create_app(self.settings)
        headers = {"X-Workspace-Id": "b" * 32, **auth_headers("admin-user")}
        with (
            patch("src.workflows.query_pipeline.GroqClient", return_value=provider),
            patch("src.workflows.query_pipeline._document_embedder", return_value=embedder),
            TestClient(app, headers=headers) as web,
        ):
            session = web.post("/api/sessions").json()["session_id"]

            # Conflicting evidence (10 vs 20) triggers escalation; approval completes with conflict disclosure.
            r_conflict = web.post(
                "/api/query",
                json={"session_id": session, "question": "How many employees are there; what does the staffing document say?"},
            ).json()["run_id"]
            web.get(f"/api/runs/{r_conflict}/events")
            paused = web.get(f"/api/runs/{r_conflict}").json()
            self.assertEqual(paused["status"], "awaiting_approval")
            self.assertEqual(paused["escalation"]["category"], "conflicting_evidence")

            web.post(f"/api/runs/{r_conflict}/decision", json={"decision": "approve"})
            web.get(f"/api/runs/{r_conflict}/events")
            completed = web.get(f"/api/runs/{r_conflict}").json()
            self.assertEqual(completed["status"], "completed")
            self.assertIn("disagree", completed["answer"])

            # Repeated SQL failures in a session trigger repeated_failure escalation.
            r_fail = web.post(
                "/api/query", json={"session_id": session, "question": "How many employees are in missing_table?"},
            ).json()["run_id"]
            web.get(f"/api/runs/{r_fail}/events")
            failed_esc = web.get(f"/api/runs/{r_fail}").json()
            self.assertEqual(failed_esc["status"], "awaiting_approval")
            self.assertEqual(failed_esc["escalation"]["category"], "repeated_failure")
