from __future__ import annotations

from text_to_sql.storage.query_cache import cache_sql, get_cached_sql

from tests.support import DatabaseTestCase


class QueryCacheTests(DatabaseTestCase):
    def test_cache_normalizes_expires_and_tracks_schema(self) -> None:
        cache_sql(self.state_path, "Count employees", "schema-a", "model", "SELECT 1", 60, now=100)
        self.assertEqual(
            get_cached_sql(self.state_path, "  COUNT   employees ", "schema-a", "model", now=120),
            "SELECT 1",
        )
        self.assertIsNone(get_cached_sql(self.state_path, "Count employees", "schema-b", "model", now=120))
        self.assertIsNone(get_cached_sql(self.state_path, "Count employees", "schema-a", "model", now=161))
