from __future__ import annotations

import hashlib
import json
import time
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.agents.contracts import AgentRequest, AgentStatus, Intent, SqlAgentInput, UserIdentity
from src.agents.sql_agent import run_sql_agent
from src.app import create_app
from src.config.settings import load_settings
from src.retrieval.documents.ingest import DocumentIngestor
from src.storage.document_index import DocumentIndex
from tests.integration.test_rag_agent import CorpusEmbedder
from tests.support import (
    TEST_ISSUER,
    DatabaseTestCase,
    FakeGroq,
    auth_headers,
    auth_settings,
    issue_token,
)


class AuthAndIsolationTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.grants = {
            "admin-user": {"role": "data_admin"},
            "dept-1-analyst": {"role": "department_analyst", "department_ids": [1]},
            "dept-2-analyst": {"role": "department_analyst", "department_ids": [2]},
            "reader-managers": {"role": "chat_reader", "groups": ["group:managers"]},
            "reader-basic": {"role": "chat_reader"},
        }
        self.base_settings = {
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "DOCUMENT_INDEX_PATH": self.root / "documents.db",
            "QUERY_CACHE_TTL_SECONDS": 3600,
            **auth_settings(self.grants),
        }

    def test_authentication_failures_reject_without_exposing_data(self) -> None:
        unconfigured = create_app({"DATABASE_PATH": self.database_path, "STATE_DB_PATH": self.state_path})
        with TestClient(unconfigured) as web:
            self.assertEqual(web.get("/api/schema", headers=auth_headers("admin-user")).status_code, 503)

        app = create_app(self.base_settings)
        workspace = {"X-Workspace-Id": "a" * 32}
        with TestClient(app) as web:
            for method, path in (
                ("GET", "/api/schema"),
                ("GET", "/api/sessions"),
                ("POST", "/api/sessions"),
                ("GET", f"/api/sessions/{'f' * 32}"),
                ("POST", "/api/query"),
                ("GET", f"/api/runs/{'f' * 32}"),
                ("GET", f"/api/runs/{'f' * 32}/events"),
            ):
                kwargs = {"json": {"question": "Count employees"}} if method == "POST" and path == "/api/query" else {}
                response = web.request(method, path, headers=workspace, **kwargs)
                self.assertEqual(response.status_code, 401, (method, path, response.text))
                self.assertEqual(response.headers.get("www-authenticate"), "Bearer")

            bad_tokens = (
                "not-a-jwt",
                issue_token("admin-user", ttl_seconds=-10, iat=int(time.time()) - 100),
                issue_token("admin-user", issuer="https://evil.example.com/"),
                issue_token("admin-user", audience="wrong-audience"),
                issue_token("admin-user", kid="unknown-kid"),
                issue_token("admin-user", typ="JWT"),
                issue_token("admin-user", algorithm="HS256", key="secret-key-for-hmac-forgery-test-32bytes"),
            )
            for token in bad_tokens:
                response = web.get("/api/schema", headers={"Authorization": f"Bearer {token}"})
                self.assertEqual(response.status_code, 401)
                self.assertNotIn("departments", response.text)

            ungranted = web.get("/api/schema", headers=auth_headers("unlisted-user"))
            self.assertEqual(ungranted.status_code, 403)
            self.assertNotIn("departments", ungranted.text)

    def test_sse_stream_stops_when_token_expires(self) -> None:
        app = create_app(self.base_settings)
        with TestClient(app) as web:
            token = issue_token("admin-user", ttl_seconds=1)
            headers = {"Authorization": f"Bearer {token}"}
            client = FakeGroq(["SELECT COUNT(*) FROM employees"])
            with patch("src.workflows.query_pipeline.GroqClient", return_value=client):
                run_id = web.post("/api/query", headers=headers, json={"question": "Count employees"}).json()["run_id"]
                web.get(f"/api/runs/{run_id}/events", headers=headers)
            time.sleep(1.1)
            expired_stream = web.get(f"/api/runs/{run_id}/events", headers=headers)
            self.assertEqual(expired_stream.status_code, 401)

    def test_rbac_chat_reader_cannot_access_schema_or_sql(self) -> None:
        app = create_app(self.base_settings)
        headers = {"X-Workspace-Id": "a" * 32, **auth_headers("reader-basic")}
        with (
            patch("src.workflows.query_pipeline.GroqClient") as provider,
            patch("src.agents.sql_agent.execute_select") as execute,
            TestClient(app, headers=headers) as web,
        ):
            schema = web.get("/api/schema")
            self.assertEqual(schema.status_code, 403)
            self.assertNotIn("employees", schema.text)

            run_id = web.post("/api/query", json={"question": "Count employees"}).json()["run_id"]
            web.get(f"/api/runs/{run_id}/events")
            run = web.get(f"/api/runs/{run_id}").json()
            self.assertEqual(run["status"], "failed")
            self.assertIn("not permitted", run["error"])
            self.assertIsNone(run["results"])
            provider.assert_not_called()
            execute.assert_not_called()

        # Direct call to run_sql_agent also enforces role and refuses SQL execution.
        settings = load_settings(self.base_settings)
        request = AgentRequest(
            "direct-sql-1",
            UserIdentity(workspace_id=None, user_id="reader-basic", role="chat_reader"),
            None,
            "Count employees",
            Intent.SQL,
        )
        outcome = run_sql_agent(SqlAgentInput(request), settings=settings, client=FakeGroq(["SELECT 1"]))
        self.assertEqual(outcome.status, AgentStatus.FAILED)
        self.assertEqual(outcome.errors[0].code, "sql_forbidden")

    def test_department_row_level_restrictions_and_cache_isolation(self) -> None:
        app = create_app(self.base_settings)
        dept1_headers = auth_headers("dept-1-analyst")
        dept2_headers = auth_headers("dept-2-analyst")
        admin_headers = auth_headers("admin-user")
        client = FakeGroq([
            "SELECT COUNT(*) AS employee_count FROM employees",
            "SELECT COUNT(*) AS employee_count FROM employees",
            "SELECT COUNT(*) AS employee_count FROM employees",
            "SELECT COUNT(*) FROM main.employees",
        ])
        with patch("src.workflows.query_pipeline.GroqClient", return_value=client), TestClient(app) as web:
            def ask(headers: dict[str, str], question: str) -> dict:
                run_id = web.post("/api/query", headers=headers, json={"question": question}).json()["run_id"]
                web.get(f"/api/runs/{run_id}/events", headers=headers)
                return web.get(f"/api/runs/{run_id}", headers=headers).json()

            dept1 = ask(dept1_headers, "Count employees")
            dept2 = ask(dept2_headers, "Count employees")
            admin = ask(admin_headers, "Count employees")
            self.assertEqual(dept1["results"]["rows"], [[3]])
            self.assertEqual(dept2["results"]["rows"], [[3]])
            self.assertEqual(admin["results"]["rows"], [[10]])
            self.assertEqual(client.call_count, 3)

            # Attempting to bypass TEMP VIEW via main.employees fails security validation.
            bypass = ask(dept1_headers, "How many staff are in main?")
            self.assertEqual(bypass["status"], "failed")
            self.assertIsNone(bypass["results"])

    def test_document_access_control_and_revocation_hides_prior_evidence(self) -> None:
        doc_dir = self.root / "docs"
        doc_dir.mkdir()
        (doc_dir / "shared.md").write_text("# Shared Policy\n\nAll staff receive 10 leave days.", encoding="utf-8")
        (doc_dir / "managers.md").write_text("# Manager Policy\n\nSecret manager bonus is 25 percent.", encoding="utf-8")
        user_digest = hashlib.sha256(
            json.dumps((TEST_ISSUER, "reader-basic"), separators=(",", ":")).encode()
        ).hexdigest()
        (doc_dir / "personal.md").write_text("# Personal Note\n\nPersonal onboarding checklist.", encoding="utf-8")

        index = DocumentIndex(self.root / "documents.db")
        embedder = CorpusEmbedder()
        DocumentIngestor(index, embedder).ingest_directory(
            doc_dir,
            source_id="corp",
            permissions_by_path={
                "shared.md": ["audience:chat"],
                "managers.md": ["group:managers"],
                "personal.md": [f"user:{user_digest}"],
            },
        )

        app = create_app(self.base_settings)
        provider = FakeGroq([])
        provider.select_answer_evidence = Mock(return_value=json.dumps({
            "document_ids": ["D1"], "possible_conflicts": [],
        }))
        with (
            patch("src.workflows.query_pipeline.GroqClient", return_value=provider),
            patch("src.workflows.query_pipeline._document_embedder", return_value=embedder),
            TestClient(app) as web,
        ):
            mgr_headers = {"X-Workspace-Id": "a" * 32, **auth_headers("reader-managers")}
            basic_headers = {"X-Workspace-Id": "a" * 32, **auth_headers("reader-basic")}

            basic_run_id = web.post(
                "/api/query", headers=basic_headers, json={"question": "What is the manager bonus policy?"},
            ).json()["run_id"]
            web.get(f"/api/runs/{basic_run_id}/events", headers=basic_headers)
            basic_run = web.get(f"/api/runs/{basic_run_id}", headers=basic_headers).json()
            self.assertNotIn("25 percent", json.dumps(basic_run))

            mgr_session = web.post("/api/sessions", headers=mgr_headers).json()["session_id"]
            mgr_run_id = web.post(
                "/api/query",
                headers=mgr_headers,
                json={"session_id": mgr_session, "question": "What is the manager bonus policy?"},
            ).json()["run_id"]
            web.get(f"/api/runs/{mgr_run_id}/events", headers=mgr_headers)
            mgr_run = web.get(f"/api/runs/{mgr_run_id}", headers=mgr_headers).json()
            self.assertEqual(mgr_run["status"], "completed")
            self.assertIn("25 percent", mgr_run["answer"])

            # Revoke group:managers access from managers.md.
            DocumentIngestor(index, embedder).ingest_directory(
                doc_dir,
                source_id="corp",
                permissions_by_path={
                    "shared.md": ["audience:chat"],
                    "managers.md": ["group:executives"],
                    "personal.md": [f"user:{user_digest}"],
                },
            )
            self.assertEqual(web.get(f"/api/runs/{mgr_run_id}", headers=mgr_headers).status_code, 404)
            revoked_sse = web.get(f"/api/runs/{mgr_run_id}/events", headers=mgr_headers)
            self.assertIn("Workflow run not found.", revoked_sse.text)
            convo = web.get(f"/api/sessions/{mgr_session}", headers=mgr_headers).json()
            self.assertEqual(convo["turns"], [])

    def test_cross_user_isolation_with_identical_workspace_header(self) -> None:
        app = create_app(self.base_settings)
        shared_workspace = "b" * 32
        admin_a_headers = {"X-Workspace-Id": shared_workspace, **auth_headers("admin-user")}
        analyst_b_headers = {"X-Workspace-Id": shared_workspace, **auth_headers("dept-1-analyst")}
        client = FakeGroq([
            "SELECT COUNT(*) FROM employees",
            "SELECT COUNT(*) FROM employees",
        ])
        with patch("src.workflows.query_pipeline.GroqClient", return_value=client), TestClient(app) as web:
            session_a = web.post("/api/sessions", headers=admin_a_headers).json()["session_id"]
            run_a = web.post(
                "/api/query",
                headers=admin_a_headers,
                json={"session_id": session_a, "question": "Count employees"},
            ).json()["run_id"]
            web.get(f"/api/runs/{run_a}/events", headers=admin_a_headers)

            # User B sends the exact same X-Workspace-Id header but cannot see or use User A's resources.
            self.assertEqual(web.get("/api/sessions", headers=analyst_b_headers).json(), [])
            self.assertEqual(web.get(f"/api/sessions/{session_a}", headers=analyst_b_headers).status_code, 404)
            self.assertEqual(
                web.post(
                    "/api/query",
                    headers=analyst_b_headers,
                    json={"session_id": session_a, "question": "Count employees"},
                ).status_code,
                404,
            )
            self.assertEqual(web.get(f"/api/runs/{run_a}", headers=analyst_b_headers).status_code, 404)
            self.assertIn(
                "Workflow run not found.",
                web.get(f"/api/runs/{run_a}/events", headers=analyst_b_headers).text,
            )

            # User B creates their own session under the same X-Workspace-Id; cache and memory are isolated.
            session_b = web.post("/api/sessions", headers=analyst_b_headers).json()["session_id"]
            run_b = web.post(
                "/api/query",
                headers=analyst_b_headers,
                json={"session_id": session_b, "question": "Count employees"},
            ).json()["run_id"]
            web.get(f"/api/runs/{run_b}/events", headers=analyst_b_headers)
            result_b = web.get(f"/api/runs/{run_b}", headers=analyst_b_headers).json()
            self.assertEqual(result_b["results"]["rows"], [[3]])
            self.assertFalse(any(event["metadata"].get("cache_hit") for event in result_b["events"]))
            self.assertFalse(any(event["metadata"].get("answer_cache_hit") for event in result_b["events"]))
            self.assertEqual(client.call_count, 2)
