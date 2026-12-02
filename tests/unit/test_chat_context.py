import json
import unittest

from text_to_sql.agents.chat_context import context_counter, utf8_size
from text_to_sql.storage.memory import MemoryTurn
from text_to_sql.workflows.memory_retrieval import _fit_memory


class ChatContextTests(unittest.TestCase):
    def test_context_budget_counts_utf8_and_keeps_newest_turn(self) -> None:
        recent = [MemoryTurn("最新の質問", "SELECT 1", None), MemoryTurn("古い質問" * 25, "SELECT 2", None)]
        kept = _fit_memory(recent, 80, utf8_size, oldest_first=True)
        self.assertLessEqual(len(kept.encode("utf-8")), 80)
        self.assertEqual(json.loads(kept), [{"question": "最新の質問", "sql": "SELECT 1"}])

    def test_context_with_no_capacity_has_no_partial_json(self) -> None:
        self.assertEqual(_fit_memory([MemoryTurn("Count students", "SELECT 1", None)], 1, utf8_size), "")

    def test_context_keeps_more_than_four_turns_when_they_fit(self) -> None:
        newest_first = [MemoryTurn(f"Question {index}", None, None) for index in range(8, 0, -1)]
        kept = _fit_memory(newest_first, 4096, utf8_size, oldest_first=True)
        self.assertEqual([item["question"] for item in json.loads(kept)], [
            f"Question {index}" for index in range(1, 9)
        ])

    def test_unrecognized_model_uses_conservative_estimate(self) -> None:
        count, estimated = context_counter("other-model")
        self.assertTrue(estimated)
        self.assertEqual(count("こんにちは"), 15)
