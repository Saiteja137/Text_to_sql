from __future__ import annotations

import re
from unittest import TestCase

from src.retrieval.documents.parsers import TextBlock
from src.retrieval.documents.ranking import fit_context, prepare_query, rerank
from src.storage.document_index import Artifact, DocumentRecord, IndexedChunk, SearchCandidate


def candidate(text, chunk_id, *, cosine=None, dense_rank=None, keyword_rank=None, section=None):
    doc = DocumentRecord("doc", "source", "travel.md", Artifact("a", "hash", "model"), 1, (), "timestamp")
    return SearchCandidate(IndexedChunk(doc, chunk_id, TextBlock(text, section=section)), cosine, dense_rank, keyword_rank)


class DocumentRankingTests(TestCase):
    def test_query_preparation_uses_literal_keyword_terms(self) -> None:
        query = prepare_query('  What is the TRAVEL \n limit? NEAR("*") Travel ')
        self.assertEqual(query.text, 'What is the TRAVEL limit? NEAR("*") Travel')
        self.assertEqual(query.fts_query, '"travel" OR "limit" OR "near"')
        self.assertEqual(prepare_query("what is it?").terms, ())

    def test_fusion_reranks_for_coverage_and_rejects_generic_matches(self) -> None:
        query = prepare_query("travel refund limit")
        generic = candidate("Travel plans", "1", cosine=0.1, dense_rank=3, keyword_rank=3)
        semantic_only = candidate("Trip repayments have a cap", "2", cosine=0.75, dense_rank=1)
        covered = candidate("The travel refund limit is forty euros", "3", keyword_rank=1, section="Travel refund limit")
        hybrid = candidate("Travel refund limit is forty euros", "4", cosine=0.7, dense_rank=2, keyword_rank=2)
        result = rerank(query, [generic, semantic_only, covered, hybrid], min_cosine=0.45)
        self.assertEqual([item.candidate.chunk.chunk_id for item in result], ["4", "3", "2"])
        self.assertEqual(result[0].scores.cosine, 0.7)
        self.assertEqual(result[1].scores.keyword_rank, 1)
        self.assertIsNone(result[-1].scores.keyword_rank)

    def test_context_budget_skips_redundancy_and_keeps_passages_intact(self) -> None:
        def offsets(text):
            return [match.span() for match in re.finditer(r"\S+", text)]

        query = prepare_query("travel")
        best = candidate("Travel expenses need a receipt", "1", cosine=0.9, dense_rank=1, keyword_rank=1)
        duplicate = candidate("Travel expenses need a receipt", "2", cosine=0.8, dense_rank=2, keyword_rank=2)
        oversized = candidate("Travel expenses are recorded by finance and stored in the central ledger", "3",
                              cosine=0.7, dense_rank=3, keyword_rank=3)
        short = candidate("Travel excludes weekends", "4", cosine=0.6, dense_rank=4, keyword_rank=4)
        ranked = rerank(query, [best, duplicate, oversized, short], min_cosine=0.45)
        selected, used = fit_context(ranked, top_k=2, token_budget=8, token_offsets=offsets)
        self.assertEqual([item.candidate.chunk.chunk_id for item in selected], ["1", "4"])
        self.assertEqual(used, 8)
