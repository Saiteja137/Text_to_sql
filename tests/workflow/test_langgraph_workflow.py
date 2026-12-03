from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from groq import APIStatusError

from src.storage.database import read_schema
from src.workflows.langgraph_workflow import GenerationError, run_sql_workflow
from src.agents.groq_client import GroqClient
from src.observability.tracking import TrackingAgent, create_tracking_run, get_tracking_run

from tests.support import DatabaseTestCase, FakeGroq


def completion(sql: str) -> SimpleNamespace:
    return SimpleNamespace(
        id="test-completion",
        choices=[SimpleNamespace(
            finish_reason="stop",
            message=SimpleNamespace(content=json.dumps({
                "sql": sql, "relevant": True, "reason": "Returns employees.",
            })),
        )],
    )


class LangGraphWorkflowTests(DatabaseTestCase):
    def test_rate_limit_retry_shares_budget_and_preserves_sql_feedback(self) -> None:
        run_id = "rate-limit"
        create_tracking_run(self.state_path, run_id)
        response = httpx.Response(
            429, headers={"Retry-After": "3"},
            request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        )
        rate_limited = APIStatusError(
            "Rate limited", response=response, body={"code": "rate_limit_exceeded"},
        )
        with (
            patch("src.agents.groq_client.Groq") as sdk,
            patch("src.workflows.langgraph_workflow.time.sleep") as wait,
        ):
            request = sdk.return_value.chat.completions.create
            request.side_effect = [
                completion("SELECT * FROM missing"),
                rate_limited,
                completion("SELECT employee_name FROM employees"),
            ]
            sql, attempts, _ = run_sql_workflow(
                question="Show employees",
                database_path=str(self.database_path),
                max_attempts=3,
                query_timeout_seconds=5,
                client=GroqClient("test-key", "test-model"),
                tracker=TrackingAgent(self.state_path, run_id),
            )
            self.assertEqual((sql, attempts), ("SELECT employee_name FROM employees", 3))
            self.assertEqual(request.call_count, 3)
            self.assertEqual(request.call_args_list[1].kwargs, request.call_args_list[2].kwargs)
            self.assertIn("no such table: missing", request.call_args.kwargs["messages"][1]["content"])
            wait.assert_called_once_with(3)

    def test_retry_sends_full_context_in_model_request(self) -> None:
        run_id = "retry-context"
        create_tracking_run(self.state_path, run_id)
        question = "How many employees are there?"
        rejected_sql = "SELECT COUNT(*) FROM missing_table"
        corrected_sql = "SELECT COUNT(*) FROM employees"

        with patch("src.agents.groq_client.Groq") as sdk:
            request = sdk.return_value.chat.completions.create
            request.side_effect = [completion(rejected_sql), completion(corrected_sql)]
            sql, attempts, _ = run_sql_workflow(
                question=question,
                database_path=str(self.database_path),
                max_attempts=2,
                query_timeout_seconds=5,
                client=GroqClient("test-key", "openai/gpt-oss-120b"),
                tracker=TrackingAgent(self.state_path, run_id),
            )

        self.assertEqual((sql, attempts), (corrected_sql, 2))
        original, retry = (call.kwargs for call in request.call_args_list)
        system, user = retry["messages"]
        self.assertEqual((system["role"], user["role"]), ("system", "user"))
        self.assertIn("exactly one SELECT query", system["content"])
        self.assertEqual(system, original["messages"][0])
        payload = json.loads(user["content"])
        self.assertEqual(payload["question"], question)
        schema = read_schema(self.database_path)
        self.assertEqual(payload["schema"], schema.full_prompt)
        self.assertLess(len(schema.prompt), len(schema.full))
        run = get_tracking_run(self.state_path, run_id)
        assert run is not None
        schema_event = next(
            event for event in run["events"] if event["stage"] == "schema" and event["status"] == "completed"
        )
        narrowed = read_schema(self.database_path, question=question)
        self.assertEqual(schema_event["metadata"]["schema"], narrowed.prompt)
        self.assertNotEqual(narrowed.prompt, payload["schema"])
        self.assertEqual(payload["previous_sql"], rejected_sql)
        self.assertIn("Schema validation failed: no such table: missing_table", payload["validation_error"])
        self.assertEqual(retry["model"], "openai/gpt-oss-120b")
        self.assertEqual(retry["reasoning_effort"], "medium")
        self.assertEqual(retry["max_completion_tokens"], 2048)
        self.assertTrue(retry["response_format"]["json_schema"]["strict"])
        self.assertFalse(retry["stream"])

    def test_workflow_reuses_cached_sql_without_model_call(self) -> None:
        client = FakeGroq(["SELECT COUNT(*) FROM employees", "SELECT COUNT(*) FROM employees"])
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
        self.assertTrue(any(event["metadata"].get("cache_hit") for event in run["events"]))
        self.assertFalse(any(event["stage"] == "schema" for event in run["events"]))

        with closing(sqlite3.connect(self.database_path)) as database, database:
            database.execute("ALTER TABLE employees ADD COLUMN office TEXT")
        create_tracking_run(self.state_path, "third")
        run_sql_workflow(tracker=TrackingAgent(self.state_path, "third"), **common)  # type: ignore[arg-type]
        rebuilt = get_tracking_run(self.state_path, "third")
        assert rebuilt is not None
        stages = [event["stage"] for event in rebuilt["events"]]
        self.assertLess(stages.index("cache"), stages.index("schema"))
        self.assertEqual(client.call_count, 2)

    def test_workflow_stops_after_three_invalid_attempts(self) -> None:
        create_tracking_run(self.state_path, "retry")
        client = FakeGroq(["DELETE FROM employees"] * 3)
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
