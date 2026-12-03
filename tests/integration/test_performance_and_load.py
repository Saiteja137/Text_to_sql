from __future__ import annotations

import asyncio
import statistics
import threading
import time
import tracemalloc
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from src.agents.groq_client import GeneratedQuery
from src.app import create_app
from src.config.quota_policy import QuotaPolicy
from src.storage.pool import close_all_pools, get_readonly_pool
from tests.support import DatabaseTestCase, auth_headers, auth_settings


class PerformanceAndLoadTests(DatabaseTestCase):
    def tearDown(self) -> None:
        close_all_pools()
        super().tearDown()

    def test_connection_pool_reuses_connections_and_health_and_cancel(self) -> None:
        pool = get_readonly_pool(self.database_path)
        with pool.acquire() as c1:
            id1 = id(c1)
        with pool.acquire() as c2:
            id2 = id(c2)
        self.assertEqual(id1, id2)

        grants = {"user-a": {"role": "data_admin"}, "user-b": {"role": "data_admin"}}
        app = create_app({
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            **auth_settings(grants),
        })
        entered = threading.Event()
        release = threading.Event()

        class SlowGroq:
            def generate_and_evaluate(self, *args: str) -> GeneratedQuery:
                entered.set()
                release.wait(timeout=5)
                return GeneratedQuery("SELECT COUNT(*) FROM employees", True, "ok")

        with patch("src.workflows.query_pipeline.GroqClient", return_value=SlowGroq()), TestClient(app) as web:
            health = web.get("/api/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")

            a_headers = auth_headers("user-a")
            b_headers = auth_headers("user-b")
            run_id = web.post("/api/query", headers=a_headers, json={"question": "Count employees"}).json()["run_id"]
            self.assertTrue(entered.wait(timeout=3))

            # User B cannot cancel User A's run.
            self.assertEqual(web.post(f"/api/runs/{run_id}/cancel", headers=b_headers).status_code, 404)

            # User A cancels their active run.
            cancelled = web.post(f"/api/runs/{run_id}/cancel", headers=a_headers)
            self.assertEqual(cancelled.status_code, 200)
            self.assertEqual(cancelled.json()["status"], "cancelled")
            release.set()

            run = web.get(f"/api/runs/{run_id}", headers=a_headers).json()
            self.assertEqual(run["status"], "failed")
            self.assertIn("cancelled", run["error"])

    def test_local_concurrent_load_throughput_latency_and_memory(self) -> None:
        users = [f"load-user-{i}" for i in range(12)]
        grants = {u: {"role": "data_admin"} for u in users}
        app = create_app({
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "QUOTA_POLICY": QuotaPolicy(
                requests_per_minute=100,
                max_concurrent_global=16,
                max_concurrent_per_user=4,
                queue_wait_seconds=10.0,
            ),
            **auth_settings(grants),
        })

        class FastFakeGroq:
            def generate_and_evaluate(self, *args: str) -> GeneratedQuery:
                return GeneratedQuery("SELECT COUNT(*) FROM employees", True, "ok")

        async def run_load() -> dict[str, float]:
            submit_latencies: list[float] = []
            e2e_latencies: list[float] = []

            async def one_request(client: httpx.AsyncClient, user: str, question: str) -> None:
                headers = auth_headers(user)
                t0 = time.perf_counter()
                resp = await client.post("/api/query", headers=headers, json={"question": question})
                t1 = time.perf_counter()
                self.assertEqual(resp.status_code, 202, resp.text)
                submit_latencies.append((t1 - t0) * 1000)

                run_id = resp.json()["run_id"]
                ev = await client.get(f"/api/runs/{run_id}/events", headers=headers)
                self.assertEqual(ev.status_code, 200)
                t2 = time.perf_counter()
                e2e_latencies.append((t2 - t0) * 1000)

                status = await client.get(f"/api/runs/{run_id}", headers=headers)
                self.assertEqual(status.json()["status"], "completed")

            tracemalloc.start()
            started = time.perf_counter()
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver",
            ) as client:
                tasks = [
                    one_request(client, users[i % len(users)], "Hi!" if i % 3 == 0 else "Count employees")
                    for i in range(24)
                ]
                await asyncio.gather(*tasks)
            total_s = time.perf_counter() - started
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            submit_sorted = sorted(submit_latencies)
            e2e_sorted = sorted(e2e_latencies)
            p50_submit = statistics.median(submit_sorted)
            p95_submit = submit_sorted[int(0.95 * (len(submit_sorted) - 1))]
            p50_e2e = statistics.median(e2e_sorted)
            p95_e2e = e2e_sorted[int(0.95 * (len(e2e_sorted) - 1))]
            throughput = len(e2e_latencies) / total_s
            return {
                "requests": len(e2e_latencies),
                "total_s": round(total_s, 3),
                "throughput_rps": round(throughput, 2),
                "submit_p50_ms": round(p50_submit, 2),
                "submit_p95_ms": round(p95_submit, 2),
                "e2e_p50_ms": round(p50_e2e, 2),
                "e2e_p95_ms": round(p95_e2e, 2),
                "peak_traced_mb": round(peak_bytes / (1024 * 1024), 2),
            }

        with patch("src.workflows.query_pipeline.GroqClient", return_value=FastFakeGroq()):
            metrics = asyncio.run(run_load())
        print("\nLOAD_TEST_METRICS:", metrics)
        self.assertEqual(metrics["requests"], 24)
        self.assertGreater(metrics["throughput_rps"], 1.0)
        self.assertLess(metrics["submit_p50_ms"], 2500.0)
        self.assertLess(metrics["submit_p95_ms"], 10000.0)
