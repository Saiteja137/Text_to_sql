from __future__ import annotations

from text_to_sql.storage.query_cache import (
    answer_cache_key, cache_answer, cache_sql, get_cached_answer, get_cached_sql,
)

from tests.support import DatabaseTestCase


class QueryCacheTests(DatabaseTestCase):
    def test_answer_cache_requires_the_same_evidence_and_scope_before_expiry(self) -> None:
        result = {"columns": ["count"], "rows": [[10]], "truncated": False}
        args = ("Count employees", "schema", "workspace-a", "SELECT COUNT(*) FROM employees")
        key = answer_cache_key(*args, result)
        cache_answer(self.state_path, key, "There are 10 employees.", 60, now=100)
        self.assertEqual(get_cached_answer(self.state_path, key, now=120), "There are 10 employees.")
        self.assertIsNone(get_cached_answer(self.state_path, key, now=160))
        changed_rows = answer_cache_key(*args, {**result, "rows": [[11]]})
        changed_workspace = answer_cache_key(args[0], args[1], "workspace-b", args[3], result)
        self.assertIsNone(get_cached_answer(self.state_path, changed_rows, now=120))
        self.assertIsNone(get_cached_answer(self.state_path, changed_workspace, now=120))

    def test_cache_normalizes_expires_and_tracks_schema(self) -> None:
        cache_sql(self.state_path, "Count employees", "schema-a", "model", "SELECT 1", 60, now=100)
        self.assertEqual(
            get_cached_sql(self.state_path, "  COUNT   employees ", "schema-a", "model", now=120),
            "SELECT 1",
        )
        self.assertIsNone(get_cached_sql(self.state_path, "Count employees", "schema-b", "model", now=120))
        self.assertIsNone(get_cached_sql(self.state_path, "Count employees", "schema-a", "model", now=161))
