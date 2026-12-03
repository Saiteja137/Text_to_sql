from __future__ import annotations

import re
import sqlite3
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from src.agents.contracts import (
    AgentRequest, AgentStatus, DocumentFilters, Intent, MultiAgentState, RagAgentInput, UserIdentity,
)
from src.agents.rag_agent import RagConfig, run_rag_agent
from src.retrieval.documents.ingest import DocumentIngestor
from src.storage.document_index import DocumentIndex
from tests.integration.test_document_ingestion import write_pdf


class CorpusEmbedder:
    revision = "rag-fixture-v1"

    def token_offsets(self, text):
        return [match.span() for match in re.finditer(r"\S+", text)]

    def embed(self, texts):
        vectors = []
        for text in texts:
            lowered = text.casefold()
            if "neptune" in lowered or "mileage" in lowered:
                vector = [0.0, 0.0, 1.0]
            elif any(word in lowered for word in ("visit", "suppl", "vacation")):
                vector = [0.0, 1.0, 0.0]
            elif "optional" in lowered:
                vector = [0.8, 0.6, 0.0]
            else:
                vector = [1.0, 0.0, 0.0]
            vectors.append(vector)
        return vectors


class RagAgentIntegrationTests(TestCase):
    def setUp(self) -> None:
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.source = self.root / "docs"
        self.source.mkdir()
        self.index = DocumentIndex(self.root / "retrieval.db")
        self.embedder = CorpusEmbedder()

    def ingest(self, source_id="policies", **kwargs):
        results = DocumentIngestor(self.index, self.embedder).ingest_directory(
            self.source, source_id=source_id, **kwargs,
        )
        self.assertTrue(results)
        self.assertTrue(all(row.status != "failed" for row in results), results)
        return results

    def ask(
        self, question, *, principals=("group:employees",), filters=DocumentFilters(), config=RagConfig(), rewritten=None,
    ):
        request = AgentRequest("document-turn", UserIdentity("group:employees"), None, question, Intent.RAG,
                               rewritten_question=rewritten)
        output = run_rag_agent(RagAgentInput(request, principals, filters), index=self.index,
                               embedder=self.embedder, config=config)
        return MultiAgentState(request).merge(output)

    def test_semantic_and_keyword_search_produce_evidence_without_an_answer(self) -> None:
        (self.source / "travel.md").write_text("# Travel\n\nTaxi costs require an original receipt", encoding="utf-8")
        (self.source / "mileage.md").write_text("# Mileage reimbursement\n\nMileage reimbursement is fifty cents", encoding="utf-8")
        self.ingest(default_permissions=["group:employees"])
        semantic = self.ask("Can I reclaim cab fares?", config=RagConfig(top_k=1)).rag
        self.assertEqual(semantic.status, AgentStatus.SUCCEEDED)
        self.assertEqual(semantic.chunks[0].title, "travel.md")
        self.assertIsNone(semantic.chunks[0].scores.keyword_rank)
        with patch.object(self.embedder, "embed", return_value=[[0.0, 1.0, 0.0]]):
            state = self.ask("And mileage?", rewritten="What is the mileage reimbursement?", config=RagConfig(top_k=1))
        evidence = state.rag.chunks[0]
        self.assertEqual(evidence.title, "mileage.md")
        self.assertEqual(evidence.document_version, "1")
        self.assertEqual(evidence.section, "Mileage reimbursement")
        self.assertEqual(evidence.scores.keyword_rank, 1)
        self.assertEqual(state.rag.citations[0].evidence_id, evidence.chunk_id)
        self.assertGreater(state.rag.context_tokens, 0)
        self.assertEqual(state.agent_statuses["sql"], AgentStatus.NOT_RUN)
        self.assertIsNone(state.final_response)

    def test_access_checks_apply_before_candidate_limit_and_deduplication(self) -> None:
        (self.source / "a-private.md").write_text("# Travel\n\nTaxi receipt is mandatory for travel", encoding="utf-8")
        (self.source / "b-public.md").write_text("# Travel\n\nTaxi receipt is optional for travel", encoding="utf-8")
        (self.source / "c-alias.md").write_text("# Travel\n\nTaxi receipt is optional for travel", encoding="utf-8")
        self.ingest(permissions_by_path={
            "a-private.md": ["group:finance"], "b-public.md": ["group:employees"], "c-alias.md": ["group:finance"],
        })
        config = RagConfig(top_k=1, candidate_k=1)
        state = self.ask("Travel taxi receipt", config=config)
        self.assertEqual(state.rag.status, AgentStatus.SUCCEEDED)
        self.assertEqual([item.relative_path for item in state.rag.chunks], ["b-public.md"])
        semantic_only = self.ask("Can I reclaim cab fares?", config=config).rag
        self.assertEqual([item.relative_path for item in semantic_only.chunks], ["b-public.md"])
        self.assertIsNone(semantic_only.chunks[0].scores.keyword_rank)
        denied_filter = self.ask("Travel taxi receipt", filters=DocumentFilters(relative_path="a-private.md")).rag
        self.assertEqual(denied_filter.status, AgentStatus.NO_EVIDENCE)
        denied = self.ask("Travel taxi receipt", principals=(), config=config)
        self.assertEqual(denied.rag.status, AgentStatus.NO_EVIDENCE)
        self.assertFalse(denied.rag.citations)
        public = self.index.document("policies", "b-public.md")
        state = self.ask("Travel taxi receipt", filters=DocumentFilters(document_id=public.document_id))
        self.assertEqual(state.rag.chunks[0].document_id, public.document_id)

    def test_metadata_filters_and_replaced_keyword_rows(self) -> None:
        write_pdf(self.source / "manual.pdf")
        self.ingest(default_permissions=["group:employees"])
        output = self.ask("Travel receipts", filters=DocumentFilters(
            source_id="policies", relative_path="manual.pdf", page_number=2, section="Travel", document_version=1,
        )).rag
        self.assertEqual(output.status, AgentStatus.SUCCEEDED)
        self.assertEqual([chunk.page_number for chunk in output.chunks], [2])
        self.assertIn("page 2", output.citations[0].label)
        self.assertEqual(self.ask("Travel receipts", filters=DocumentFilters(source_id="other")).rag.status,
                         AgentStatus.NO_EVIDENCE)
        file = self.source / "office.md"
        file.write_text("# Office supplies\n\nOrder staplers at reception", encoding="utf-8")
        self.ingest(default_permissions=["group:employees"])
        file.write_text("# Office supplies\n\nOrder paper at reception", encoding="utf-8")
        self.ingest(default_permissions=["group:employees"])
        with self.index._connect() as db:
            old = db.execute("SELECT rowid FROM document_keywords WHERE document_keywords MATCH 'staplers'").fetchall()
        self.assertEqual(old, [])
        new = self.ask("Where can I order paper?", filters=DocumentFilters(relative_path="office.md")).rag
        self.assertEqual(new.chunks[0].document_version, "2")

    def test_empty_irrelevant_budget_and_failure_have_no_citations(self) -> None:
        self.assertEqual(self.ask("Taxi fares").rag.errors[0].code, "no_matches")
        (self.source / "travel.md").write_text("# Travel\n\nTaxi fares require receipts", encoding="utf-8")
        self.ingest(default_permissions=["group:employees"])
        for state, code in (
            (self.ask("what is it?"), "empty_query"),
            (self.ask("Orbital period of Neptune"), "insufficient_evidence"),
            (self.ask("Travel taxi fares", config=RagConfig(context_tokens=1)), "insufficient_evidence"),
        ):
            self.assertEqual((state.rag.status, state.rag.errors[0].code), (AgentStatus.NO_EVIDENCE, code))
            self.assertFalse(state.rag.chunks)
            self.assertFalse(state.rag.citations)
        with patch.object(self.index, "search_candidates", side_effect=sqlite3.OperationalError("db unavailable")):
            failed = self.ask("Travel taxi fares").rag
        self.assertEqual(failed.status, AgentStatus.FAILED)
        self.assertEqual(failed.errors[0].code, "retrieval_failed")

    def test_existing_index_backfills_keywords_once(self) -> None:
        (self.source / "travel.md").write_text("# Travel\n\nTaxi fares require receipts", encoding="utf-8")
        self.ingest(default_permissions=["group:employees"])
        with self.index._connect() as db:
            db.execute("DROP TRIGGER document_keyword_insert")
            db.execute("DROP TRIGGER document_keyword_delete")
            db.execute("DROP TABLE document_keywords")
        self.index = DocumentIndex(self.index.path)
        self.assertEqual(self.ask("Travel taxi fares").rag.chunks[0].scores.keyword_rank, 1)
        self.embedder.revision = "different-model"
        self.assertEqual(self.ask("Travel taxi fares").rag.errors[0].code, "no_matches")
