"""Opt-in checks using real local models and SQLite; no Groq API calls.

Run after python -m src.retrieval.setup with RUN_SEMANTIC_MODEL_TESTS=1.
"""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from src.agents.chat_context import utf8_size
from src.config.settings import load_settings
from src.observability.tracking import TrackingAgent, create_tracking_run, get_tracking_run
from src.retrieval.semantic import get_semantic_retriever
from src.storage.conversations import create_session, initialize_conversations
from src.workflows.memory_retrieval import retrieve_memory
from src.workflows.query_pipeline import run_pipeline
from tests.support import DatabaseTestCase, FakeGroq


class SqlFixtureClient(FakeGroq):
    """Seed a test cache from actual SQLite rows without a paid generation call."""

    def answer_question(self, evidence: str, *, on_text=None) -> str:
        self.answer_requests.append(evidence)
        return ", ".join(str(row[0]) for row in json.loads(evidence)["rows"])


@unittest.skipUnless(os.getenv("RUN_SEMANTIC_MODEL_TESTS") == "1", "Requires installed local models")
class RealSemanticMemoryTests(DatabaseTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.settings = load_settings({
            "STATE_DB_PATH": self.state_path, "DATABASE_PATH": self.database_path,
            "SEMANTIC_RETRIEVAL_ENABLED": True,
        })
        self.retrieval = get_semantic_retriever(self.settings, "mine")
        self.assertIsNotNone(self.retrieval, "Run python -m src.retrieval.setup first")
        initialize_conversations(self.state_path)

    def test_real_models_find_paraphrases_and_reject_changed_requests(self) -> None:
        original = "Which students enrolled in 2021?"
        paraphrase = "What are the names of students who joined in 2021?"
        ranked = self.retrieval.rank(paraphrase, ["How much do employees earn?", original])
        self.assertEqual(ranked[0].question, original)
        accepted, score, reason = self.retrieval.equivalent(paraphrase, original)
        self.assertTrue(accepted, (score, reason))
        for changed in [
            "Which students enrolled in 2022?", "How many students enrolled in 2021?",
            "Which students enrolled before 2021?", "Which students did not enroll in 2021?",
            "Which students enrolled in 2021 and have a scholarship?",
            "Which employees joined in 2021?",
        ]:
            with self.subTest(changed=changed):
                self.assertFalse(self.retrieval.equivalent(changed, original)[0])

    def test_semantic_short_and_long_term_memory(self) -> None:
        prior = create_session(self.state_path, "mine")["session_id"]
        current = create_session(self.state_path, "mine")["session_id"]
        original = "How much do employees earn?"
        create_tracking_run(self.state_path, "prior", conversation=(prior, "mine", original))
        TrackingAgent(self.state_path, "prior").record("response", "completed", "Done", metadata={
            "sql": "SELECT salary FROM employees",
        })
        for session, field in [(prior, "history"), (current, "examples")]:
            memory = retrieve_memory(
                self.state_path, "mine", session, "new", "Show staff remuneration",
                max_tokens=2048, count_tokens=utf8_size, semantic=self.retrieval,
            )
            self.assertEqual(json.loads(getattr(memory, field))[0]["question"], original)
            self.assertEqual(memory.mode, "semantic_hybrid")

    def test_semantic_cache_skips_both_groq_calls_across_sessions_and_promotes_alias(self) -> None:
        sql = "SELECT student_name FROM students WHERE enrollment_year = 2021"
        provider = SqlFixtureClient([sql, sql, sql.replace("2021", "2022")])

        def ask(question: str, run: str, workspace: str = "mine"):
            chat = create_session(self.state_path, workspace)["session_id"]
            create_tracking_run(self.state_path, run, conversation=(chat, workspace, question))
            run_pipeline(self.settings, run, question, chat, workspace)
            result = get_tracking_run(self.state_path, run)
            self.assertEqual(result["status"], "completed", result["error"])
            return result

        with patch("src.workflows.query_pipeline.GroqClient", return_value=provider):
            original = ask("Which students enrolled in 2021?", "first")
            paraphrase = ask("What are the names of students who joined in 2021?", "paraphrase")
            repeated = ask("What are the names of students who joined in 2021?", "repeated")
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(len(provider.answer_requests), 1)
        for result in [paraphrase, repeated]:
            self.assertEqual(result["results"], original["results"])
            self.assertTrue(any(event["metadata"].get("cache_hit") for event in result["events"]))
            self.assertTrue(any(event["metadata"].get("answer_cache_hit") for event in result["events"]))
        decision = next(e for e in paraphrase["events"] if e["metadata"].get("candidates"))
        self.assertEqual(decision["metadata"]["question_match"], "semantic")
        self.assertTrue(decision["metadata"]["candidates"][0]["accepted"])
        with patch("src.workflows.query_pipeline.GroqClient", return_value=provider):
            isolated = ask("What are the names of students who joined in 2021?", "isolated", "other")
            changed = ask("What are the names of students who joined in 2022?", "changed")
        for result in [isolated, changed]:
            self.assertFalse(any(event["metadata"].get("cache_hit") for event in result["events"]))
        self.assertNotEqual(changed["results"], original["results"])
        self.assertEqual(provider.call_count, 3)
