from __future__ import annotations

from src.storage.query_cache import (
    answer_evidence_hash, cache_answer, cache_question_context, cache_sql,
    get_cached_answer, get_cached_questions, get_cached_sql, question_cache_key,
)

from tests.support import DatabaseTestCase


class QueryCacheTests(DatabaseTestCase):
    def test_question_context_expires_and_stays_within_its_workspace(self) -> None:
        cache_question_context(self.state_path, "workspace-a", "Count employees in 2025", 60, now=100)
        self.assertEqual(get_cached_questions(self.state_path, "workspace-a", now=120), ["Count employees in 2025"])
        self.assertEqual(get_cached_questions(self.state_path, "workspace-b", now=120), [])
        self.assertEqual(get_cached_questions(self.state_path, "workspace-a", now=160), [])

    def test_answer_cache_requires_the_same_evidence_and_scope_before_expiry(self) -> None:
        result = {"columns": ["count"], "rows": [[10]], "truncated": False}
        sql = "SELECT COUNT(*) FROM employees"
        key = question_cache_key("Count employees", "schema", "workspace-a")
        evidence = answer_evidence_hash(sql, result)
        cache_answer(self.state_path, key, evidence, "There are 10 employees.", 60, now=100)
        normalized_key = question_cache_key("  COUNT   employees ", "schema", "workspace-a")
        self.assertEqual(get_cached_answer(self.state_path, normalized_key, evidence, now=120), "There are 10 employees.")
        self.assertIsNone(get_cached_answer(self.state_path, key, evidence, now=160))
        changed_rows = answer_evidence_hash(sql, {**result, "rows": [[11]]})
        changed_workspace = question_cache_key("Count employees", "schema", "workspace-b")
        self.assertIsNone(get_cached_answer(self.state_path, key, changed_rows, now=120))
        self.assertIsNone(get_cached_answer(self.state_path, changed_workspace, evidence, now=120))

    def test_cache_normalizes_expires_and_tracks_schema(self) -> None:
        cache_sql(self.state_path, "Count employees", "schema-a", "model", "SELECT 1", 60, now=100)
        self.assertEqual(
            get_cached_sql(self.state_path, "  COUNT   employees ", "schema-a", "model", now=120),
            "SELECT 1",
        )
        self.assertIsNone(get_cached_sql(self.state_path, "Count employees", "schema-b", "model", now=120))
        self.assertIsNone(get_cached_sql(self.state_path, "Count employees", "schema-a", "model", now=161))

    def test_quoted_filter_values_keep_case_and_spacing(self) -> None:
        question = 'List programs named "AI  Lab"'
        cache_sql(self.state_path, question, "schema", "model", "SELECT 1", 60, now=100)
        self.assertEqual(get_cached_sql(self.state_path, question, "schema", "model", now=120), "SELECT 1")
        for changed in ('List programs named "ai  lab"', 'List programs named "AI Lab"'):
            self.assertIsNone(get_cached_sql(self.state_path, changed, "schema", "model", now=120))
