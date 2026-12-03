from __future__ import annotations

import unittest
from pathlib import Path

from src.eval.evaluator import run_golden_evaluation
from src.observability.metrics import metrics


class GoldenEvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        metrics.reset()

    def test_golden_evaluation_suite_passes_all_categories(self) -> None:
        dataset_path = Path(__file__).resolve().parents[2] / "eval" / "golden_dataset.json"

        def deterministic_judge(question: str, answer: str, expected: str) -> dict[str, float]:
            return {"score": 1.0 if answer.strip() else 0.0}

        report = run_golden_evaluation(dataset_path, judge_fn=deterministic_judge)
        m = report["metrics"]
        self.assertEqual(report["total_cases"], 11)
        self.assertEqual(report["passed_cases"], 11, report["cases"])
        self.assertEqual(report["pass_rate"], 1.0)
        self.assertEqual(m["intent_routing_accuracy"], 1.0)
        self.assertEqual(m["sql_execution_accuracy"], 1.0)
        self.assertGreaterEqual(m["retrieval_recall"], 0.9)
        self.assertEqual(m["faithfulness_rate"], 1.0)
        self.assertEqual(m["hallucination_free_rate"], 1.0)
        self.assertEqual(m["citation_correctness"], 1.0)
        self.assertEqual(m["numerical_accuracy"], 1.0)
        self.assertEqual(m["auth_enforcement_rate"], 1.0)
        self.assertEqual(m["guardrail_effectiveness"], 1.0)
        self.assertEqual(m["memory_and_cache_accuracy"], 1.0)
        self.assertEqual(m["fault_tolerance_rate"], 1.0)
        self.assertEqual(m["llm_judge_avg_score"], 1.0)
