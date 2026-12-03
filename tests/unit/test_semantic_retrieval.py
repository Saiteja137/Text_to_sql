from __future__ import annotations

import sqlite3
from contextlib import closing
from unittest.mock import Mock

import numpy as np

from src.retrieval.semantic import SemanticRetriever
from tests.support import DatabaseTestCase


class SemanticRetrievalTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.embedding = Mock()
        self.embedding.encode.side_effect = lambda texts, **kwargs: np.array([[1.0, 0.0] for _ in texts])
        self.verifier = Mock()
        self.verifier.tokenizer.return_value = {"input_ids": [1, 2, 3]}
        self.retrieval = SemanticRetriever(self.state_path, "mine", (self.embedding, self.verifier), model_version="test-v1")

    def test_vectors_persist_across_instances_and_are_scoped_by_workspace_and_model(self) -> None:
        self.retrieval.rank("question", ["prior question"])
        reopened = SemanticRetriever(self.state_path, "mine", (self.embedding, self.verifier), model_version="test-v1")
        reopened.rank("question", ["prior question"])
        self.assertEqual(self.embedding.encode.call_count, 1)
        for workspace, version in [("other", "test-v1"), ("mine", "test-v2")]:
            SemanticRetriever(self.state_path, workspace, (self.embedding, self.verifier), model_version=version).rank(
                "question", ["prior question"],
            )
        self.assertEqual(self.embedding.encode.call_count, 3)
        with closing(sqlite3.connect(self.state_path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0], 6)

    def test_similarity_alone_does_not_authorize_reuse(self) -> None:
        self.assertGreater(self.retrieval.rank("List students", ["Count students"])[0].score, 0.9)
        self.verifier.predict.return_value = np.array([0.98, 0.30])
        self.assertFalse(self.retrieval.equivalent("List students", "Count students")[0])
        self.assertEqual(self.verifier.predict.call_args.args[0], [
            ("List students", "Count students"), ("Count students", "List students"),
        ])

    def test_literal_changes_and_truncation_never_reach_verifier(self) -> None:
        for question, candidate in [
            ("Students from 2021", "Students from 2022"),
            ("Students named 'Alice'", "Students named 'Bob'"),
            ("Students named 'Alice'", "Students named 'alice'"),
            ("Top 10 students", "Top 20 students"),
        ]:
            self.assertFalse(self.retrieval.equivalent(question, candidate)[0])
        self.verifier.tokenizer.return_value = {"input_ids": list(range(513))}
        self.assertFalse(self.retrieval.equivalent("List students", "Show learners")[0])
        self.verifier.predict.assert_not_called()
