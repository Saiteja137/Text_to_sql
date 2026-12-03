from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.app import create_app
from src.observability.model_call import ModelCall

from tests.support import DatabaseTestCase, FakeGroq, auth_headers, auth_settings


class ConversationTests(DatabaseTestCase):
    def test_list_paraphrase_reuses_sql_and_answer_but_year_change_generates_sql(self) -> None:
        app = create_app({"DATABASE_PATH": self.database_path, "STATE_DB_PATH": self.state_path, **auth_settings()})
        client = FakeGroq([
            "SELECT student_name FROM students WHERE enrollment_year = 2021",
            "SELECT student_name FROM students WHERE enrollment_year = 2022",
        ])
        with patch("src.workflows.query_pipeline.GroqClient", return_value=client), TestClient(
            app, headers={"X-Workspace-Id": "b" * 32, **auth_headers()},
        ) as web:
            def ask(question: str) -> dict:
                chat = web.post("/api/sessions").json()["session_id"]
                run_id = web.post("/api/query", json={"session_id": chat, "question": question}).json()["run_id"]
                web.get(f"/api/runs/{run_id}/events")
                return web.get(f"/api/runs/{run_id}").json()

            first = ask("List student names for enrollment year 2021")
            equivalent = ask("Could you show me the student names for enrollment year 2021?")
            self.assertEqual(first["results"], equivalent["results"])
            self.assertTrue(any(event["metadata"].get("cache_hit") for event in equivalent["events"]))
            self.assertTrue(any(event["metadata"].get("answer_cache_hit") for event in equivalent["events"]))
            self.assertEqual(client.call_count, 1)

            changed = ask("Could you show me the student names for enrollment year 2022?")
            self.assertNotEqual(changed["results"]["rows"], first["results"]["rows"])
            self.assertFalse(any(event["metadata"].get("cache_hit") for event in changed["events"]))
            self.assertTrue(any(event["metadata"].get("question_match") == "partial" for event in changed["events"]))
            self.assertEqual(client.call_count, 2)

    def test_greeting_and_out_of_scope_chat_skip_sql_retries(self) -> None:
        app = create_app({"DATABASE_PATH": self.database_path, "STATE_DB_PATH": self.state_path, **auth_settings()})
        client = FakeGroq(["SELECT COUNT(*) FROM employees", "SELECT COUNT(*) FROM employees"])
        with (
            patch("src.workflows.query_pipeline.GroqClient", return_value=client) as provider,
            TestClient(app, headers={"X-Workspace-Id": "c" * 32, **auth_headers()}) as web,
        ):
            session = web.post("/api/sessions").json()["session_id"]

            def ask(question: str) -> dict:
                response = web.post("/api/query", json={"session_id": session, "question": question})
                self.assertEqual(response.status_code, 202)
                run_id = response.json()["run_id"]
                web.get(f"/api/runs/{run_id}/events")
                return web.get(f"/api/runs/{run_id}").json()

            greeting = ask("Hi!")
            self.assertEqual(greeting["status"], "completed")
            self.assertIn("Student Assistant", greeting["answer"])
            self.assertIsNone(greeting["error"])
            self.assertIsNone(greeting["sql"])
            self.assertEqual(greeting["attempts"], 0)
            provider.assert_not_called()

            data = ask("Hi, how many employees are there?")
            self.assertEqual(data["results"]["rows"], [[10]])
            self.assertEqual(client.call_count, 1)

            with patch.object(client, "generate_and_evaluate") as generate:
                unsupported = ask("What is the weather?")
                generate.assert_not_called()
            self.assertEqual(unsupported["status"], "completed")
            self.assertIn("college database", unsupported["answer"])
            self.assertIsNone(unsupported["results"])
            self.assertIsNone(unsupported["error"])
            self.assertFalse(any(event["stage"] == "retry" for event in unsupported["events"]))

            self.assertEqual(ask("Thanks!")["status"], "completed")
            self.assertEqual(ask("And the total?")["status"], "completed")
            history = json.loads(client.requests[-1][4])
            self.assertEqual([turn["question"] for turn in history], ["Hi, how many employees are there?"])
            self.assertEqual(len(web.get(f"/api/sessions/{session}").json()["turns"]), 5)

    def test_department_paraphrases_reuse_both_stages_and_refresh_when_rows_change(self) -> None:
        app = create_app({
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "QUERY_CACHE_TTL_SECONDS": 3600,
            **auth_settings(),
        })
        question = "how many employtees are in each department?"
        sql = """
            SELECT d.department_name, COUNT(e.employee_id) AS employee_count
            FROM departments d LEFT JOIN employees e USING (department_id)
            GROUP BY d.department_id, d.department_name ORDER BY d.department_id
        """.strip()
        client = FakeGroq([
            "SELECT COUNT(*) FROM students", sql, "SELECT course_name FROM courses",
            "SELECT COUNT(*) FROM employees WHERE department_id = 1",
        ])
        with patch("src.workflows.query_pipeline.GroqClient", return_value=client), TestClient(
            app, headers={"X-Workspace-Id": "e" * 32, **auth_headers()},
        ) as web:
            session = web.post("/api/sessions").json()["session_id"]

            def ask(text: str, chat: str = session) -> dict:
                response = web.post("/api/query", json={"session_id": chat, "question": text})
                self.assertEqual(response.status_code, 202, response.text)
                run_id = response.json()["run_id"]
                web.get(f"/api/runs/{run_id}/events")
                run = web.get(f"/api/runs/{run_id}").json()
                self.assertEqual(run["status"], "completed")
                return run

            ask("Count students")
            original = ask(question)
            repeated = ask(question)
            other_chat = web.post("/api/sessions").json()["session_id"]
            paraphrase = ask("count of employess from departrments]", other_chat)
            corrected = ask("how many employees in eacj department", other_chat)
            self.assertEqual(client.call_count, 2)
            self.assertEqual(repeated["answer"], original["answer"])
            self.assertEqual(paraphrase["answer"], original["answer"])
            self.assertEqual(corrected["answer"], original["answer"])
            for line in (
                "Artificial Intelligence: 3 employees", "Computer Science: 3 employees",
                "Mathematics: 2 employees", "Business: 1 employee", "Student Services: 1 employee",
            ):
                self.assertIn(line, original["answer"])
            self.assertTrue(any(event["metadata"].get("cache_hit") for event in repeated["events"]))
            for indicator in ("repeated_question", "cache_hit", "question_cache_hit"):
                self.assertTrue(any(event["metadata"].get(indicator) for event in paraphrase["events"]))

            with closing(sqlite3.connect(self.database_path)) as db, db:
                db.execute("UPDATE employees SET department_id = 2 WHERE employee_id = 1")
            refreshed = ask("Staff count per department", other_chat)
            self.assertEqual(client.call_count, 2)
            self.assertIn("Artificial Intelligence: 2 employees", refreshed["answer"])
            self.assertIn("Computer Science: 4 employees", refreshed["answer"])
            self.assertNotEqual(refreshed["results"]["rows"], original["results"]["rows"])
            self.assertFalse(any(event["metadata"].get("answer_cache_hit") for event in refreshed["events"]))

            ask("List courses")
            later = ask(question)
            self.assertEqual(client.call_count, 3)
            self.assertEqual(later["answer"], refreshed["answer"])
            self.assertTrue(any(event["metadata"].get("answer_cache_hit") for event in later["events"]))
            filtered = ask("How many employees are in the Artificial Intelligence department?", other_chat)
            self.assertEqual(filtered["results"]["rows"], [[2]])
            self.assertEqual(client.call_count, 4)
            self.assertFalse(any(event["metadata"].get("cache_hit") for event in filtered["events"]))

    def test_token_usage_is_saved_per_model_call_and_conversation_turn(self) -> None:
        app = create_app({"DATABASE_PATH": self.database_path, "STATE_DB_PATH": self.state_path, **auth_settings()})
        client = FakeGroq(["SELECT COUNT(*) FROM employees"])
        generate = client.generate_and_evaluate

        def create_client(*args, on_usage):
            def generate_with_usage(*prompt):
                on_usage(ModelCall("generate_and_evaluate", 0.25, 40, 10, 50))
                return generate(*prompt)

            client.generate_and_evaluate = generate_with_usage
            return client

        with (
            patch("src.workflows.query_pipeline.GroqClient", side_effect=create_client),
            TestClient(app, headers={"X-Workspace-Id": "d" * 32, **auth_headers()}) as web,
        ):
            session_id = web.post("/api/sessions").json()["session_id"]
            run_id = web.post("/api/query", json={
                "session_id": session_id, "question": "Count employees",
            }).json()["run_id"]
            events = web.get(f"/api/runs/{run_id}/events").text
            snapshots = [json.loads(line[6:]) for line in events.splitlines() if line.startswith("data: ")]
            self.assertIn("Count: 10", snapshots[-1]["answer"])
            self.assertIsNone(snapshots[-1]["answer_draft"])
            run = web.get(f"/api/runs/{run_id}").json()
            turn = web.get(f"/api/sessions/{session_id}").json()["turns"][0]
            for result in (run, turn):
                self.assertEqual((result["prompt_tokens"], result["completion_tokens"], result["total_tokens"]), (40, 10, 50))
                self.assertGreaterEqual(result["updated_at"], result["created_at"])
            calls = [event["metadata"] for event in run["events"] if event["stage"] == "usage"]
            self.assertEqual([call["total_tokens"] for call in calls], [50])
            self.assertEqual([call["elapsed_seconds"] for call in calls], [0.25])

    def test_empty_query_keeps_original_result_and_citation(self) -> None:
        app = create_app({"DATABASE_PATH": self.database_path, "STATE_DB_PATH": self.state_path, **auth_settings()})
        client = FakeGroq(["SELECT employee_name FROM employees WHERE employee_id = -1"])
        with (
            patch("src.workflows.query_pipeline.GroqClient", return_value=client),
            TestClient(app, headers={"X-Workspace-Id": "c" * 32, **auth_headers()}) as web,
        ):
            session_id = web.post("/api/sessions").json()["session_id"]
            run_id = web.post("/api/query", json={"session_id": session_id, "question": "Count employees"}).json()["run_id"]
            web.get(f"/api/runs/{run_id}/events")
            run = web.get(f"/api/runs/{run_id}").json()
            self.assertEqual((run["status"], run["current_stage"]), ("completed", "response"))
            self.assertIn("no matching records", run["answer"])
            self.assertEqual(run["results"]["rows"], [])
            self.assertEqual(run["events"][-1]["metadata"]["coverage"], "empty")
            self.assertEqual(run["events"][-1]["metadata"]["citations"][0]["evidence_id"], run_id)

    def test_chat_history_memory_cache_and_workspace_scope(self) -> None:
        settings = {
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "QUERY_CACHE_TTL_SECONDS": 3600,
            "CHAT_CONTEXT_MAX_TOKENS": 512,
            **auth_settings(),
        }
        headers = auth_headers()
        workspace = {"X-Workspace-Id": "a" * 32, **headers}
        other_workspace = {"X-Workspace-Id": "b" * 32, **headers}
        client = FakeGroq([
            "SELECT COUNT(*) FROM employees",
            "SELECT d.department_name, COUNT(e.employee_id) AS employee_count FROM departments d "
            "LEFT JOIN employees e USING (department_id) GROUP BY d.department_id ORDER BY d.department_id",
            "SELECT COUNT(*) FROM employees",
            "SELECT COUNT(*) FROM employees",
        ])
        with (
            patch("src.workflows.query_pipeline.GroqClient", return_value=client),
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
            self.assertIn("Count: 10", answered["answer"])
            self.assertEqual(answered["results"]["rows"], [[10]])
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
            self.assertTrue(any(event["metadata"].get("answer_cache_hit") for event in repeated["events"]))
            self.assertTrue(any(event["metadata"].get("question_match") == "exact" for event in repeated["events"]))

            second = new_chat()
            partial = ask(second, "Count employees by department")
            self.assertTrue(any(event["metadata"].get("question_match") == "partial" for event in partial["events"]))
            self.assertFalse(any(event["metadata"].get("cache_hit") for event in partial["events"]))
            self.assertEqual(
                json.loads(client.requests[-1][6]), {"question": "Count employees", "shared_terms": ["count", "employee"]},
            )
            self.assertNotIn("Count employees", client.requests[-1][5])
            stages = [event["stage"] for event in partial["events"]]
            self.assertLess(stages.index("question_cache"), stages.index("cache"))
            self.assertEqual(partial["results"]["rows"][0], ["Artificial Intelligence", 3])
            follow_up = ask(second, "And what is the total?")
            context = follow_up["context"]
            self.assertEqual(context["max_tokens"], 512)
            self.assertGreater(context["used_tokens"], 0)
            self.assertLessEqual(context["used_tokens"], context["max_tokens"])
            self.assertIn("Count employees by department", client.requests[-1][4])
            self.assertIn("Count: 10", follow_up["answer"])
            self.assertEqual(web.get(f"/api/sessions/{second}", headers=other_workspace).status_code, 404)
            self.assertEqual(web.get("/api/sessions", headers=other_workspace).json(), [])
            other_chat = web.post("/api/sessions", headers=other_workspace).json()["session_id"]
            response = web.post(
                "/api/query", headers=other_workspace,
                json={"session_id": other_chat, "question": "Count employees"},
            )
            self.assertEqual(response.status_code, 202, response.text)
            other_run_id = response.json()["run_id"]
            web.get(f"/api/runs/{other_run_id}/events")
            other_run = web.get(f"/api/runs/{other_run_id}").json()
            self.assertEqual(other_run["status"], "completed")
            self.assertFalse(any(event["metadata"].get("answer_cache_hit") for event in other_run["events"]))
            self.assertEqual(client.call_count, 4)

        with TestClient(create_app(settings), headers=workspace) as reopened:
            conversation = reopened.get(f"/api/sessions/{second}").json()
            self.assertEqual(conversation["title"], "Count employees by department")
            self.assertEqual([turn["question"] for turn in conversation["turns"]], [
                "Count employees by department", "And what is the total?",
            ])
            self.assertEqual(conversation["turns"][0]["results"]["rows"][0], ["Artificial Intelligence", 3])
            self.assertIn("Artificial Intelligence: 3 employees", conversation["turns"][0]["answer"])
            self.assertEqual(conversation["turns"][1]["context"], context)
