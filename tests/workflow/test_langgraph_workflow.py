from __future__ import annotations

from text_to_sql.langgraph_workflow import GenerationError, run_sql_workflow
from text_to_sql.tracking import TrackingAgent, create_tracking_run, get_tracking_run

from tests.support import DatabaseTestCase, FakeOpenAI


class LangGraphWorkflowTests(DatabaseTestCase):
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
