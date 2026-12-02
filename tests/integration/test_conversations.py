from __future__ import annotations

import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from text_to_sql.app import create_app

from tests.support import DatabaseTestCase, FakeOpenAI


class ConversationTests(DatabaseTestCase):
    def test_chat_history_memory_cache_and_workspace_scope(self) -> None:
        settings = {
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "QUERY_CACHE_TTL_SECONDS": 3600,
        }
        workspace = {"X-Workspace-Id": "a" * 32}
        other_workspace = {"X-Workspace-Id": "b" * 32}
        client = FakeOpenAI(["SELECT COUNT(*) FROM employees"] * 3)
        with (
            patch("text_to_sql.app.OpenAIClient", return_value=client),
            TestClient(create_app(settings), headers=workspace) as web,
        ):
            def new_chat() -> str:
                response = web.post("/api/sessions")
                self.assertEqual(response.status_code, 201)
                return response.json()["session_id"]

            def ask(chat: str, question: str) -> dict:
                response = web.post("/api/query", json={"session_id": chat, "question": question})
                self.assertEqual(response.status_code, 202, response.text)
                run_id = response.json()["run_id"]
                events = web.get(f"/api/runs/{run_id}/events").text
                snapshots = [json.loads(line[6:]) for line in events.splitlines() if line.startswith("data: ")]
                self.assertEqual(snapshots[-1]["status"], "completed")
                return snapshots[-1]

            first = new_chat()
            ask(first, "Count employees")
            repeated = ask(new_chat(), "Count employees")
            self.assertTrue(any(
                event["metadata"].get("cache_hit") for event in repeated["events"]
            ))
            self.assertEqual(client.call_count, 1)

            second = new_chat()
            ask(second, "Count employees by department")
            self.assertIn("Count employees", client.requests[-1][5])
            ask(second, "And what is the total?")
            self.assertIn("Count employees by department", client.requests[-1][4])
            self.assertEqual(web.get(f"/api/sessions/{second}", headers=other_workspace).status_code, 404)
            self.assertEqual(web.get("/api/sessions", headers=other_workspace).json(), [])

        with TestClient(create_app(settings), headers=workspace) as reopened:
            conversation = reopened.get(f"/api/sessions/{second}").json()
            self.assertEqual(conversation["title"], "Count employees by department")
            self.assertEqual([turn["question"] for turn in conversation["turns"]], [
                "Count employees by department", "And what is the total?",
            ])
            self.assertEqual(conversation["turns"][0]["results"]["rows"], [[10]])
