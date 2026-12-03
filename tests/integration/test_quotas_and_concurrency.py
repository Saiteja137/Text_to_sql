from __future__ import annotations

import threading
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.agents.groq_client import GeneratedQuery
from src.app import create_app
from src.config.quota_policy import QuotaPolicy
from src.observability.model_call import ModelCall
from tests.support import DatabaseTestCase, FakeGroq, auth_headers, auth_settings


class QuotaAndConcurrencyTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.grants = {
            "user-a": {"role": "data_admin"},
            "user-b": {"role": "data_admin"},
            "user-c": {"role": "data_admin"},
        }

    def _settings(self, policy: QuotaPolicy) -> dict:
        return {
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "QUOTA_POLICY": policy,
            **auth_settings(self.grants),
        }

    def test_per_user_rate_limit_isolates_users_and_skips_llm(self) -> None:
        app = create_app(self._settings(QuotaPolicy(requests_per_minute=1)))
        client = FakeGroq(["SELECT COUNT(*) FROM employees", "SELECT COUNT(*) FROM employees"])
        with patch("src.workflows.query_pipeline.GroqClient", return_value=client), TestClient(app) as web:
            a_headers = auth_headers("user-a")
            b_headers = auth_headers("user-b")

            r1 = web.post("/api/query", headers=a_headers, json={"question": "Count employees"})
            self.assertEqual(r1.status_code, 202)
            web.get(f"/api/runs/{r1.json()['run_id']}/events", headers=a_headers)

            r2 = web.post("/api/query", headers=a_headers, json={"question": "Count employees"})
            self.assertEqual(r2.status_code, 429)
            self.assertGreater(int(r2.headers["Retry-After"]), 0)

            # User B is not throttled by User A's rate limit.
            r_b = web.post("/api/query", headers=b_headers, json={"question": "Count employees"})
            self.assertEqual(r_b.status_code, 202)
            web.get(f"/api/runs/{r_b.json()['run_id']}/events", headers=b_headers)
        self.assertEqual(client.call_count, 2)

    def test_concurrent_request_limits_per_user_and_global(self) -> None:
        app = create_app(self._settings(QuotaPolicy(
            requests_per_minute=20,
            max_concurrent_per_user=1,
            max_concurrent_global=2,
        )))
        entered_a = threading.Event()
        release_a = threading.Event()
        entered_b = threading.Event()
        release_b = threading.Event()
        calls = 0

        class BlockingGroq:
            def generate_and_evaluate(self, *args: str) -> GeneratedQuery:
                nonlocal calls
                calls += 1
                if calls == 1:
                    entered_a.set()
                    release_a.wait(timeout=5)
                else:
                    entered_b.set()
                    release_b.wait(timeout=5)
                return GeneratedQuery("SELECT COUNT(*) FROM employees", True, "Relevant.")

        with patch("src.workflows.query_pipeline.GroqClient", return_value=BlockingGroq()), TestClient(app) as web:
            a_headers = auth_headers("user-a")
            b_headers = auth_headers("user-b")
            c_headers = auth_headers("user-c")

            first_a = web.post("/api/query", headers=a_headers, json={"question": "Count employees"})
            self.assertEqual(first_a.status_code, 202)
            self.assertTrue(entered_a.wait(timeout=3))

            # User A's second concurrent request is rejected with 429.
            second_a = web.post("/api/query", headers=a_headers, json={"question": "Count students"})
            self.assertEqual(second_a.status_code, 429)
            self.assertEqual(second_a.headers.get("Retry-After"), "1")

            # User B can still run concurrently while User A is active.
            first_b = web.post("/api/query", headers=b_headers, json={"question": "Count courses"})
            self.assertEqual(first_b.status_code, 202)
            self.assertTrue(entered_b.wait(timeout=3))

            # Global concurrency limit (2) is now saturated; User C gets 429 backpressure.
            first_c = web.post("/api/query", headers=c_headers, json={"question": "Count departments"})
            self.assertEqual(first_c.status_code, 429)
            self.assertEqual(first_c.headers.get("Retry-After"), "1")

            release_a.set()
            release_b.set()
            web.get(f"/api/runs/{first_a.json()['run_id']}/events", headers=a_headers)
            web.get(f"/api/runs/{first_b.json()['run_id']}/events", headers=b_headers)
        self.assertEqual(calls, 2)

    def test_token_quota_enforcement_and_user_isolation(self) -> None:
        app = create_app(self._settings(QuotaPolicy(
            requests_per_minute=20,
            user_tokens_per_window=100,
            global_tokens_per_window=250,
        )))
        client = FakeGroq(["SELECT COUNT(*) FROM employees", "SELECT COUNT(*) FROM employees"])
        generate = client.generate_and_evaluate

        def create_client(*args, on_usage):
            def with_usage(*prompt):
                on_usage(ModelCall("generate_and_evaluate", 0.1, 80, 20, 100))
                return generate(*prompt)

            client.generate_and_evaluate = with_usage
            return client

        with patch("src.workflows.query_pipeline.GroqClient", side_effect=create_client), TestClient(app) as web:
            a_headers = auth_headers("user-a")
            b_headers = auth_headers("user-b")

            r1 = web.post("/api/query", headers=a_headers, json={"question": "Count employees"})
            self.assertEqual(r1.status_code, 202)
            web.get(f"/api/runs/{r1.json()['run_id']}/events", headers=a_headers)

            # User A has consumed 100 tokens == user_tokens_per_window -> rejected without LLM call.
            r2 = web.post("/api/query", headers=a_headers, json={"question": "Count students"})
            self.assertEqual(r2.status_code, 429)
            self.assertGreater(int(r2.headers["Retry-After"]), 0)
            self.assertIn("token quota", r2.json()["detail"].lower())

            # User B still has quota available.
            r_b = web.post("/api/query", headers=b_headers, json={"question": "Count employees"})
            self.assertEqual(r_b.status_code, 202)
            web.get(f"/api/runs/{r_b.json()['run_id']}/events", headers=b_headers)
        self.assertEqual(client.call_count, 2)

    def test_provider_rate_limit_triggers_backpressure(self) -> None:
        app = create_app(self._settings(QuotaPolicy(requests_per_minute=20)))
        app.state.quota_manager.record_provider_rate_limit(3.0)
        with patch("src.workflows.query_pipeline.GroqClient") as provider, TestClient(app) as web:
            response = web.post("/api/query", headers=auth_headers("user-a"), json={"question": "Count employees"})
            self.assertEqual(response.status_code, 429)
            self.assertGreaterEqual(int(response.headers["Retry-After"]), 1)
            self.assertIn("provider rate limit", response.json()["detail"].lower())
            provider.assert_not_called()
