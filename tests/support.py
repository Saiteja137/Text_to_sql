from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from src.storage.database import initialize_database
from src.agents.groq_client import GeneratedQuery
from src.observability.tracking import initialize_tracking_store
from src.storage.query_cache import initialize_query_cache


class FakeGroq:
    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)
        self.requests: list[tuple[str, ...]] = []
        self.answer_requests: list[str] = []
        self.call_count = 0

    def generate_and_evaluate(self, *args: str) -> GeneratedQuery:
        self.requests.append(args)
        self.call_count += 1
        return GeneratedQuery(next(self.responses), True, "Relevant to the schema.")

    def answer_question(self, evidence: str, *, on_text=None) -> str:
        self.answer_requests.append(evidence)
        return "There are 10 employees."


class DatabaseTestCase(unittest.TestCase):
    def setUp(self) -> None:
        # Ordinary tests are offline. The semantic suite explicitly enables real local models.
        self.semantic_environment = patch.dict("os.environ", {"SEMANTIC_RETRIEVAL_ENABLED": "false"})
        self.semantic_environment.start()
        self.addCleanup(self.semantic_environment.stop)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.database_path = self.root / "college.db"
        self.state_path = self.root / "state.db"
        initialize_database(self.database_path)
        initialize_tracking_store(self.state_path)
        initialize_query_cache(self.state_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()
