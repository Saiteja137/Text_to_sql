from __future__ import annotations

import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from text_to_sql.app import create_app
from text_to_sql.observability.model_call import ModelCall
from text_to_sql.agents.groq_client import GroqClientError

from tests.support import DatabaseTestCase, FakeGroq


class ConversationTests(DatabaseTestCase):
    def test_token_usage_is_saved_per_model_call_and_conversation_turn(self) -> None:
        app = create_app({"DATABASE_PATH": self.database_path, "STATE_DB_PATH": self.state_path})
        client = FakeGroq(["SELECT COUNT(*) FROM employees"])
        generate = client.generate_and_evaluate
        answer = client.answer_question

        def create_client(*args, on_usage):
            def generate_with_usage(*prompt):
                on_usage(ModelCall("generate_and_evaluate", 0.25, 40, 10, 50))
                return generate(*prompt)

            def answer_with_usage(evidence):
                on_usage(ModelCall("answer_question", 0.5, 35, 5, 40))
                return answer(evidence)

            client.generate_and_evaluate = generate_with_usage
            client.answer_question = answer_with_usage
            return client

        with (
            patch("text_to_sql.workflows.query_pipeline.GroqClient", side_effect=create_client),
            TestClient(app, headers={"X-Workspace-Id": "d" * 32}) as web,
        ):
            session_id = web.post("/api/sessions").json()["session_id"]
            run_id = web.post("/api/query", json={"session_id": session_id, "question": "Count employees"}).json()["run_id"]
            web.get(f"/api/runs/{run_id}/events")
            run = web.get(f"/api/runs/{run_id}").json()
            turn = web.get(f"/api/sessions/{session_id}").json()["turns"][0]
            for result in (run, turn):
                self.assertEqual((result["prompt_tokens"], result["completion_tokens"], result["total_tokens"]), (75, 15, 90))
                self.assertGreaterEqual(result["updated_at"], result["created_at"])
            calls = [event["metadata"] for event in run["events"] if event["stage"] == "usage"]
            self.assertEqual([call["total_tokens"] for call in calls], [50, 40])
            self.assertEqual([call["elapsed_seconds"] for call in calls], [0.25, 0.5])

    def test_answer_failure_keeps_query_results_for_graph_view(self) -> None:
        app = create_app({"DATABASE_PATH": self.database_path, "STATE_DB_PATH": self.state_path})
        client = FakeGroq(["SELECT COUNT(*) FROM employees"])
        with (
            patch("text_to_sql.workflows.query_pipeline.GroqClient", return_value=client),
            patch.object(client, "answer_question", side_effect=GroqClientError("Answer provider refused the request.")),
            TestClient(app, headers={"X-Workspace-Id": "c" * 32}) as web,
        ):
            session_id = web.post("/api/sessions").json()["session_id"]
            run_id = web.post("/api/query", json={"session_id": session_id, "question": "Count employees"}).json()["run_id"]
            web.get(f"/api/runs/{run_id}/events")
            run = web.get(f"/api/runs/{run_id}").json()
            self.assertEqual((run["status"], run["current_stage"]), ("failed", "answer"))
            self.assertIsNone(run["answer"])
            self.assertEqual(run["results"]["rows"], [[10]])
            self.assertIn("available in Graph View", run["error"])

    def test_chat_history_memory_cache_and_workspace_scope(self) -> None:
        settings = {
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "QUERY_CACHE_TTL_SECONDS": 3600,
            "CHAT_CONTEXT_MAX_TOKENS": 512,
            "MEMORY_EMBEDDINGS_ENABLED": False,
        }
        workspace = {"X-Workspace-Id": "a" * 32}
        other_workspace = {"X-Workspace-Id": "b" * 32}
        client = FakeGroq(["SELECT COUNT(*) FROM employees"] * 3)
        with (
            patch("text_to_sql.workflows.query_pipeline.GroqClient", return_value=client),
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
            answered = ask(first, "Count employees")
            self.assertEqual(answered["answer"], "There are 10 employees.")
            evidence = json.loads(client.answer_requests[0])
            self.assertEqual(evidence["question"], "Count employees")
            self.assertEqual(evidence["executed_sql"], "SELECT COUNT(*) FROM employees")
            self.assertEqual(evidence["rows"], [[10]])
            stages = [event["stage"] for event in answered["events"] if event["status"] == "completed"]
            self.assertEqual(stages[-3:], ["execution", "answer", "response"])
            repeated = ask(new_chat(), "Count employees")
            self.assertTrue(any(
                event["metadata"].get("repeated_question") for event in repeated["events"]
            ))
            self.assertTrue(any(
                event["metadata"].get("cache_hit") for event in repeated["events"]
            ))
            self.assertEqual(client.call_count, 1)
            self.assertEqual(len(client.answer_requests), 2)

            second = new_chat()
            ask(second, "Count employees by department")
            self.assertIn("Count employees", client.requests[-1][5])
            follow_up = ask(second, "And what is the total?")
            context = follow_up["context"]
            self.assertEqual(context["max_tokens"], 512)
            self.assertGreater(context["used_tokens"], 0)
            self.assertLessEqual(context["used_tokens"], context["max_tokens"])
            self.assertIn("Count employees by department", client.requests[-1][4])
            self.assertEqual(
                json.loads(client.answer_requests[-1])["conversation_history"][0]["question"],
                "Count employees by department",
            )
            self.assertEqual(web.get(f"/api/sessions/{second}", headers=other_workspace).status_code, 404)
            self.assertEqual(web.get("/api/sessions", headers=other_workspace).json(), [])

        with TestClient(create_app(settings), headers=workspace) as reopened:
            conversation = reopened.get(f"/api/sessions/{second}").json()
            self.assertEqual(conversation["title"], "Count employees by department")
            self.assertEqual([turn["question"] for turn in conversation["turns"]], [
                "Count employees by department", "And what is the total?",
            ])
            self.assertEqual(conversation["turns"][0]["results"]["rows"], [[10]])
            self.assertEqual(conversation["turns"][0]["answer"], "There are 10 employees.")
            self.assertEqual(conversation["turns"][1]["context"], context)
