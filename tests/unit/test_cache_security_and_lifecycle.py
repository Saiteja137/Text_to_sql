from __future__ import annotations

import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.app import create_app
from src.config.cache_policy import CachePolicy
from src.retrieval.documents.embeddings import LocalDocumentEmbedder
from src.storage.database import invalidate_schema_cache, read_schema
from src.storage.query_cache import (
    answer_evidence_hash, cache_answer, cache_question_context, cache_sql,
    get_cached_answer, get_cached_questions, get_cached_sql, invalidate_all_caches,
    invalidate_cache_for_document, invalidate_cache_for_schema, invalidate_cache_for_scope,
    language_tag, question_cache_key,
)
from tests.support import DatabaseTestCase, FakeGroq, auth_headers, auth_settings


class CacheLifecycleAndSecurityTests(DatabaseTestCase):
    def test_versioning_language_dependencies_and_invalidation(self) -> None:
        sql = "SELECT COUNT(*) FROM employees"
        results = {"columns": ["count"], "rows": [[10]], "truncated": False}
        evidence = answer_evidence_hash(sql, results)

        cache_sql(self.state_path, "Count employees", "schema-a", "scope-1", sql, 60, now=100, cache_version="v2")
        self.assertEqual(
            get_cached_sql(self.state_path, "Count employees", "schema-a", "scope-1", now=120, cache_version="v2"),
            sql,
        )
        self.assertIsNone(
            get_cached_sql(self.state_path, "Count employees", "schema-a", "scope-1", now=120, cache_version="v3"),
        )

        # Cross-language / script isolation.
        self.assertNotEqual(language_tag("Count employees"), language_tag("Сколько сотрудников"))
        k_en = question_cache_key("Count employees", "schema-a", "scope-1")
        k_ru = question_cache_key("Сколько сотрудников", "schema-a", "scope-1")
        self.assertNotEqual(k_en, k_ru)

        # Source-document dependencies and invalidation.
        cache_answer(
            self.state_path, k_en, evidence, "Count: 10", 60, now=100,
            cache_version="v2", source_deps=[["doc-1", "1"]],
        )
        self.assertEqual(
            get_cached_answer(self.state_path, k_en, evidence, now=120, dependencies_valid=lambda _: True),
            "Count: 10",
        )
        self.assertIsNone(
            get_cached_answer(self.state_path, k_en, evidence, now=120, dependencies_valid=lambda _: False),
        )
        self.assertIsNone(
            get_cached_answer(self.state_path, k_en, evidence, now=120, cache_version="v3"),
        )
        invalidate_cache_for_document(self.state_path, "doc-1")
        self.assertIsNone(get_cached_answer(self.state_path, k_en, evidence, now=120))

        # Scope, schema, and full invalidation.
        cache_question_context(self.state_path, "scope-1:ws", "Count employees", 60, now=100)
        invalidate_cache_for_scope(self.state_path, "scope-1")
        self.assertEqual(get_cached_questions(self.state_path, "scope-1:ws", now=120), [])
        self.assertIsNone(get_cached_sql(self.state_path, "Count employees", "schema-a", "scope-1", now=120))

        cache_sql(self.state_path, "Count employees", "schema-a", "scope-1", sql, 60, now=100)
        with closing(sqlite3.connect(self.state_path)) as db:
            schema_hash = db.execute("SELECT schema_hash FROM query_cache").fetchone()[0]
        invalidate_cache_for_schema(self.state_path, schema_hash)
        self.assertIsNone(get_cached_sql(self.state_path, "Count employees", "schema-a", "scope-1", now=120))

        cache_sql(self.state_path, "Count employees", "schema-a", "scope-1", sql, 60, now=100)
        invalidate_all_caches(self.state_path)
        self.assertIsNone(get_cached_sql(self.state_path, "Count employees", "schema-a", "scope-1", now=120))

    def test_database_schema_cache_hits_and_invalidates(self) -> None:
        invalidate_schema_cache()
        with patch("src.storage.database.connect_readonly", wraps=__import__("src.storage.database", fromlist=["connect_readonly"]).connect_readonly) as spy:
            first = read_schema(self.database_path, question="Count employees", cache_ttl_seconds=60)
            second = read_schema(self.database_path, question="Count employees", cache_ttl_seconds=60)
            self.assertEqual(first, second)
            self.assertEqual(spy.call_count, 1)

            invalidate_schema_cache()
            read_schema(self.database_path, question="Count employees", cache_ttl_seconds=60)
            self.assertEqual(spy.call_count, 2)

    def test_embedding_cache_avoids_reencoding_repeated_texts(self) -> None:
        embedder = LocalDocumentEmbedder(self.root / "missing-model")
        fake_model = SimpleNamespace(
            max_seq_length=128,
            tokenizer=Mock(return_value={"input_ids": [[1, 2, 3]]}),
            encode=Mock(return_value=__import__("numpy").array([[0.1, 0.2, 0.3]])),
        )
        embedder.__dict__["revision"] = "rev-1"
        embedder.__dict__["model"] = fake_model

        first = embedder.embed(["Count employees"])
        second = embedder.embed(["Count employees"])
        self.assertEqual(first, second)
        self.assertEqual(fake_model.encode.call_count, 1)

    def test_personalized_and_date_queries_do_not_use_answer_cache(self) -> None:
        grants = {
            "admin-user": {"role": "data_admin"},
            "dept-1": {"role": "department_analyst", "department_ids": [1]},
        }
        settings = {
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "CACHE_POLICY": CachePolicy(ttl_seconds=3600, allow_semantic_answer_cache=False, allow_personalized_answer_cache=False),
            **auth_settings(grants),
        }
        client = FakeGroq([
            "SELECT COUNT(*) FROM employees",
            "SELECT COUNT(*) FROM employees",
            "SELECT COUNT(*) FROM employees",
        ])
        with patch("src.workflows.query_pipeline.GroqClient", return_value=client), TestClient(app := create_app(settings)) as web:
            dept_headers = {"X-Workspace-Id": "a" * 32, **auth_headers("dept-1")}
            session = web.post("/api/sessions", headers=dept_headers).json()["session_id"]

            r1 = web.post("/api/query", headers=dept_headers, json={"session_id": session, "question": "Count employees"}).json()["run_id"]
            web.get(f"/api/runs/{r1}/events", headers=dept_headers)
            r2 = web.post("/api/query", headers=dept_headers, json={"session_id": session, "question": "Count employees"}).json()["run_id"]
            web.get(f"/api/runs/{r2}/events", headers=dept_headers)
            run2 = web.get(f"/api/runs/{r2}", headers=dept_headers).json()
            # Personalized/row-restricted analyst never gets answer_cache_hit when allow_personalized_answer_cache=False.
            self.assertFalse(any(e["metadata"].get("answer_cache_hit") for e in run2["events"]))

            # Date-relative query bypasses SQL and answer cache.
            admin_headers = {"X-Workspace-Id": "b" * 32, **auth_headers("admin-user")}
            s_admin = web.post("/api/sessions", headers=admin_headers).json()["session_id"]
            r_date = web.post("/api/query", headers=admin_headers, json={"session_id": s_admin, "question": "Count employees this month"}).json()["run_id"]
            web.get(f"/api/runs/{r_date}/events", headers=admin_headers)
            run_date = web.get(f"/api/runs/{r_date}", headers=admin_headers).json()
            self.assertFalse(any(e["metadata"].get("cache_hit") for e in run_date["events"]))
            self.assertFalse(any(e["metadata"].get("answer_cache_hit") for e in run_date["events"]))
