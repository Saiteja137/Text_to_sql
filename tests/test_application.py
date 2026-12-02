from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from text_to_sql.app import create_app
from text_to_sql.database import initialize_database
from text_to_sql.langgraph_workflow import GenerationError, run_sql_workflow
from text_to_sql.openai_client import GeneratedQuery, OpenAIClientError
from text_to_sql.sql_safety import SqlValidationError, validate_read_only_sql
from text_to_sql.tracking import (
    TrackingAgent,
    cache_sql,
    create_tracking_run,
    get_cached_sql,
    get_tracking_run,
    initialize_tracking_store,
)


class FakeOpenAI:
    def __init__(self, responses: list[str], delay_seconds: float = 0) -> None:
        self.responses = iter(responses)
        self.call_count = 0
        self.delay_seconds = delay_seconds

    def generate_and_evaluate(self, *args: str) -> GeneratedQuery:
        self.call_count += 1
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        return GeneratedQuery(next(self.responses), True, "Relevant to the schema.")


class ApplicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.database_path = self.root / "college.db"
        self.state_path = self.root / "state.db"
        initialize_database(self.database_path)
        initialize_tracking_store(self.state_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_validator_rejects_unsafe_sql(self) -> None:
        validate_read_only_sql("SELECT COUNT(*) FROM employees", self.database_path)
        for sql in ("DELETE FROM employees", "SELECT 1; SELECT 2", "PRAGMA table_info(employees)"):
            with self.subTest(sql=sql), self.assertRaises(SqlValidationError):
                validate_read_only_sql(sql, self.database_path)

    def test_cache_normalizes_expires_and_tracks_schema(self) -> None:
        cache_sql(self.state_path, "Count employees", "schema-a", "model", "SELECT 1", 60, now=100)
        self.assertEqual(
            get_cached_sql(self.state_path, "  COUNT   employees ", "schema-a", "model", now=120),
            "SELECT 1",
        )
        self.assertIsNone(get_cached_sql(self.state_path, "Count employees", "schema-b", "model", now=120))
        self.assertIsNone(get_cached_sql(self.state_path, "Count employees", "schema-a", "model", now=161))

    def test_workflow_reuses_cached_sql_without_model_call(self) -> None:
        client = FakeOpenAI(["SELECT COUNT(*) FROM employees"])
        common = {
            "question": "How many employees are there?",
            "database_path": str(self.database_path),
            "max_attempts": 3,
            "query_timeout_seconds": 5,
            "client": client,
            "cache_store_path": self.state_path,
            "cache_model": "test-model",
            "cache_ttl_seconds": 3600,
        }
        create_tracking_run(self.state_path, "first")
        run_sql_workflow(tracker=TrackingAgent(self.state_path, "first"), **common)  # type: ignore[arg-type]
        create_tracking_run(self.state_path, "second")
        sql, _, _ = run_sql_workflow(
            tracker=TrackingAgent(self.state_path, "second"), **common  # type: ignore[arg-type]
        )
        self.assertEqual(sql, "SELECT COUNT(*) FROM employees")
        self.assertEqual(client.call_count, 1)
        run = get_tracking_run(self.state_path, "second")
        assert run is not None
        self.assertTrue(any(event["stage"] == "cache" for event in run["events"]))

    def test_workflow_stops_after_three_invalid_attempts(self) -> None:
        create_tracking_run(self.state_path, "retry")
        client = FakeOpenAI(["DELETE FROM employees"] * 3)
        with self.assertRaisesRegex(GenerationError, "after 3 attempt"):
            run_sql_workflow(
                question="Show employees",
                database_path=str(self.database_path),
                max_attempts=3,
                query_timeout_seconds=5,
                client=client,  # type: ignore[arg-type]
                tracker=TrackingAgent(self.state_path, "retry"),
            )
        self.assertEqual(client.call_count, 3)

    def test_api_executes_directly(self) -> None:
        app = create_app({
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "QUERY_CACHE_TTL_SECONDS": 3600,
            "CORS_ORIGINS": ["http://localhost:5173"],
        })
        client = FakeOpenAI(["SELECT COUNT(*) AS employee_count FROM employees"])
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


if __name__ == "__main__":
    unittest.main()
