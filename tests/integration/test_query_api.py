from __future__ import annotations

import time
from unittest.mock import patch

from fastapi.testclient import TestClient

from text_to_sql.app import create_app

from tests.support import DatabaseTestCase, FakeOpenAI


class QueryApiTests(DatabaseTestCase):
    def test_backend_root_opens_swagger_ui(self) -> None:
        app = create_app({
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
        })
        with TestClient(app) as web:
            response = web.get("/")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.url.path, "/docs")
            self.assertIn("Swagger UI", response.text)

    def test_api_retries_validation_errors_then_executes_select(self) -> None:
        app = create_app({
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "QUERY_CACHE_TTL_SECONDS": 3600,
            "CORS_ORIGINS": ["http://localhost:5173"],
        })
        client = FakeOpenAI([
            "DELETE FROM employees",
            "SELECT COUNT(*) FROM missing_table",
            "SELECT COUNT(*) AS employee_count FROM employees",
        ])
        with patch("text_to_sql.app.OpenAIClient", return_value=client), TestClient(app) as web:
            self.assertEqual(web.get("/api/config").json()["cache_enabled"], True)
            response = web.post("/api/query", json={"question": "Count employees"})
            run_id = response.json()["run_id"]
            deadline = time.monotonic() + 5
            run = web.get(f"/api/runs/{run_id}").json()
            while run["status"] not in {"completed", "failed"} and time.monotonic() < deadline:
                time.sleep(0.02)
                run = web.get(f"/api/runs/{run_id}").json()
        self.assertEqual(run["status"], "completed", run)
        self.assertEqual(run["results"]["rows"], [[10]])
        self.assertEqual(run["attempts"], 3)
        self.assertEqual(client.requests[1][2], "DELETE FROM employees")
        self.assertIn("Security validation failed", client.requests[1][3])
        self.assertEqual(client.requests[2][2], "SELECT COUNT(*) FROM missing_table")
        self.assertIn("Schema validation failed", client.requests[2][3])
        self.assertEqual(run["current_stage"], "response")
        events = run["events"]
        self.assertEqual(sum(event["stage"] == "retry" for event in events), 2)
        checks = [
            (event["metadata"]["check"], event["status"])
            for event in events
            if event["stage"] == "validation" and event["attempt"] == 3
        ]
        self.assertEqual(checks, [
            (check, status)
            for check in ("syntax", "schema", "security")
            for status in ("running", "completed")
        ])
        self.assertEqual(
            [(event["stage"], event["status"]) for event in events[-4:]],
            [
                ("execution", "running"),
                ("execution", "completed"),
                ("response", "running"),
                ("response", "completed"),
            ],
        )

    def test_missing_key_is_reported_by_api(self) -> None:
        app = create_app({
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "OPENAI_API_KEY": "",
            "CORS_ORIGINS": [],
        })
        with TestClient(app) as web:
            run_id = web.post("/api/query", json={"question": "Count employees"}).json()["run_id"]
            deadline = time.monotonic() + 5
            run = web.get(f"/api/runs/{run_id}").json()
            while run["status"] not in {"completed", "failed"} and time.monotonic() < deadline:
                time.sleep(0.02)
                run = web.get(f"/api/runs/{run_id}").json()
        self.assertEqual(run["status"], "failed")
        self.assertIn("OPENAI_API_KEY", run["error"])
