from __future__ import annotations

import sqlite3
from contextlib import closing
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.app import create_app
from src.retrieval.documents.ingest import DocumentIngestor
from src.storage.database import invalidate_schema_cache, schema_cache_identity
from src.storage.document_index import DocumentIndex
from src.storage.query_cache import answer_evidence_hash, cache_answer, get_cached_answer, question_cache_key
from tests.integration.test_rag_agent import CorpusEmbedder
from tests.support import DatabaseTestCase, FakeGroq, auth_headers, auth_settings


class KnowledgeFreshnessTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.doc_dir = self.root / "docs"
        self.doc_dir.mkdir()
        self.index_path = self.root / "documents.db"
        self.index = DocumentIndex(self.index_path)
        self.embedder = CorpusEmbedder()
        self.ingestor = DocumentIngestor(self.index, self.embedder, max_file_bytes=200)

    def test_sync_handles_add_modify_unchanged_delete_and_cache_invalidation(self) -> None:
        policy_file = self.doc_dir / "policy.md"
        extra_file = self.doc_dir / "extra.md"
        policy_file.write_text("# Policy\n\nLeave is 10 days.", encoding="utf-8")
        extra_file.write_text("# Extra\n\nRemote work is allowed.", encoding="utf-8")

        initial = self.ingestor.sync_directory(
            self.doc_dir, source_id="company", default_permissions=("audience:chat",), state_path=self.state_path,
        )
        self.assertEqual([item.status for item in initial], ["indexed", "indexed"])
        policy_doc = self.index.document("company", "policy.md")
        extra_doc = self.index.document("company", "extra.md")
        self.assertIsNotNone(policy_doc)
        self.assertEqual(policy_doc.version, 1)

        # Cache answers that depend on policy.md and extra.md.
        ev = answer_evidence_hash("SELECT 1", {"columns": ["c"], "rows": [[1]], "truncated": False})
        k_policy = question_cache_key("policy", "s", "scope")
        k_extra = question_cache_key("extra", "s", "scope")
        cache_answer(self.state_path, k_policy, ev, "10 days", 3600, source_deps=[[policy_doc.document_id, "1"]])
        cache_answer(self.state_path, k_extra, ev, "Remote ok", 3600, source_deps=[[extra_doc.document_id, "1"]])

        # Modify policy.md, delete extra.md -> policy reprocessed (v2), extra deleted, both caches invalidated.
        policy_file.write_text("# Policy\n\nLeave is 15 days.", encoding="utf-8")
        extra_file.unlink()
        synced = self.ingestor.sync_directory(
            self.doc_dir, source_id="company", default_permissions=("audience:chat",), state_path=self.state_path,
        )
        statuses = {item.path: item.status for item in synced}
        self.assertEqual(statuses, {"policy.md": "indexed", "extra.md": "deleted"})
        self.assertEqual(self.index.document("company", "policy.md").version, 2)
        self.assertIsNone(self.index.document("company", "extra.md"))
        self.assertIsNone(get_cached_answer(self.state_path, k_policy, ev))
        self.assertIsNone(get_cached_answer(self.state_path, k_extra, ev))

        # Re-sync without changes -> unchanged, zero reprocessing.
        again = self.ingestor.sync_directory(
            self.doc_dir, source_id="company", default_permissions=("audience:chat",), state_path=self.state_path,
        )
        self.assertEqual([item.status for item in again], ["unchanged"])
        sync_status = self.index.get_sync_status("company")
        self.assertEqual(sync_status["status"], "completed")
        self.assertEqual(sync_status["unchanged_count"], 1)

    def test_failed_sync_preserves_prior_version_and_recovers(self) -> None:
        doc = self.doc_dir / "handbook.md"
        doc.write_text("# Handbook\n\nValid initial handbook.", encoding="utf-8")
        self.ingestor.sync_directory(self.doc_dir, source_id="company", default_permissions=("audience:chat",))
        self.assertEqual(self.index.document("company", "handbook.md").version, 1)

        # Oversized replacement fails (> 200 bytes) -> partial_failure, v1 remains intact and searchable.
        doc.write_text("# Handbook\n\n" + ("x" * 250), encoding="utf-8")
        failed = self.ingestor.sync_directory(self.doc_dir, source_id="company", default_permissions=("audience:chat",))
        self.assertEqual(failed[0].status, "failed")
        self.assertEqual(self.index.document("company", "handbook.md").version, 1)
        status = self.index.get_sync_status("company")
        self.assertEqual(status["status"], "partial_failure")
        self.assertEqual(status["failed_count"], 1)
        self.assertIsNotNone(status["last_success_at"])

        # Fix the file -> next sync recovers to completed and publishes v2.
        doc.write_text("# Handbook\n\nUpdated valid handbook.", encoding="utf-8")
        recovered = self.ingestor.sync_directory(self.doc_dir, source_id="company", default_permissions=("audience:chat",))
        self.assertEqual(recovered[0].status, "indexed")
        self.assertEqual(self.index.document("company", "handbook.md").version, 2)
        self.assertEqual(self.index.get_sync_status("company")["status"], "completed")

    def test_schema_freshness_endpoint_and_live_database_data(self) -> None:
        (self.doc_dir / "note.md").write_text("# Note\n\nCompany note.", encoding="utf-8")
        self.ingestor.sync_directory(self.doc_dir, source_id="company", default_permissions=("audience:chat",))
        settings = {
            "DATABASE_PATH": self.database_path,
            "STATE_DB_PATH": self.state_path,
            "DOCUMENT_INDEX_PATH": self.index_path,
            "DOCUMENT_SYNC_SOURCE_ID": "company",
            **auth_settings({"admin-user": {"role": "data_admin"}}),
        }
        app = create_app(settings)
        client = FakeGroq(["SELECT COUNT(*) FROM employees", "SELECT COUNT(*) FROM employees"])
        with patch("src.workflows.query_pipeline.GroqClient", return_value=client), TestClient(app) as web:
            self.assertEqual(web.get("/api/freshness").status_code, 401)
            headers = auth_headers("admin-user")
            fresh1 = web.get("/api/freshness", headers=headers).json()
            self.assertEqual(fresh1["documents"]["status"], "completed")
            initial_schema_ver = fresh1["database"]["schema_version"]
            before_id = schema_cache_identity(self.database_path, 5.0)

            r1 = web.post("/api/query", headers=headers, json={"question": "Count employees"}).json()["run_id"]
            web.get(f"/api/runs/{r1}/events", headers=headers)
            self.assertEqual(web.get(f"/api/runs/{r1}", headers=headers).json()["results"]["rows"], [[10]])

            # Live DB row insert + DDL schema change must be reflected immediately.
            with closing(sqlite3.connect(self.database_path)) as db, db:
                db.execute("INSERT INTO employees VALUES (99, 'New Hire', 'new@example.edu', 1, 90000, '2026-01-01')")
                db.execute("CREATE TABLE temp_audit_marker (id INTEGER PRIMARY KEY)")
            invalidate_schema_cache()

            fresh2 = web.get("/api/freshness", headers=headers).json()
            self.assertGreater(fresh2["database"]["schema_version"], initial_schema_ver)
            self.assertNotEqual(schema_cache_identity(self.database_path, 5.0), before_id)

            r2 = web.post("/api/query", headers=headers, json={"question": "Count employees"}).json()["run_id"]
            web.get(f"/api/runs/{r2}/events", headers=headers)
            self.assertEqual(web.get(f"/api/runs/{r2}", headers=headers).json()["results"]["rows"], [[11]])
