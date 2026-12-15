import unittest

import numpy as np

from t2.corpus import document, query_text
from t2.full import score
from t2.pilot import evaluate


class RetrievalTest(unittest.TestCase):
    def test_bad_archives_fail_closed(self):
        queries = {"q": ("text", "a", "all")}
        pool = dict.fromkeys("abc")
        for archive in ({}, {"q": ["a", "a", "b"]}, {"q": ["a", "b", "x"]}):
            with self.assertRaises(ValueError):
                score(archive, queries, pool)
        metrics = score({"q": ["b", "c", "a"]}, queries, pool)
        self.assertEqual(metrics["all"]["n"], 1)
        self.assertEqual(metrics["all"]["mrr3"], 1 / 3)

    def test_query_cannot_use_joined_metadata(self):
        row = {
            "question": "Which year?",
            "context_id": "secret",
            "company_name": "Acme",
            "report_year": 2020,
            "program_answer": "123",
            "context": "Page text",
        }
        self.assertEqual(query_text(row), "Which year?")
        self.assertFalse(
            {"question", "context_id", "program_answer"} & document(row).keys()
        )
        self.assertEqual(
            query_text({**row, "company_name": "Other", "report_year": 2000}),
            query_text(row),
        )

    def test_ties_use_actual_return_order(self):
        scores = np.ones((4, 4))
        result, ranks = evaluate(scores, np.arange(4))
        self.assertEqual(ranks.tolist(), [[0, 1, 2]] * 4)
        self.assertAlmostEqual(result["mrr3"], (1 + 1 / 2 + 1 / 3) / 4)
        self.assertEqual(result["recall3"], 0.75)

    def test_missing_queries_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(np.ones((1, 4)), np.arange(2))
