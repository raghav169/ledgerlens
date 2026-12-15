import unittest

from t2.answers import bundle, rules
from t2.number_match import match, metrics


class AnswersTest(unittest.TestCase):
    def test_scale_sign_and_near_zero(self):
        self.assertTrue(match(-100, "1"))
        self.assertTrue(match(0.009, "0"))
        self.assertFalse(match(0.01, "0"))
        self.assertFalse(match(1.02, "1"))
        self.assertFalse(match(None, "0"))
        self.assertFalse(match("yes", "yes"))

    def test_denominator(self):
        self.assertEqual(
            metrics({"x": 10, "y": None}, {"x": "10", "y": "2"})["nm"], 0.5
        )
        with self.assertRaises(ValueError):
            metrics({"x": 10}, {"x": "10", "y": "2"})

    def test_period_direction(self):
        table = "| item | 2021 | 2020 |\n|---|---|---|\n| Revenue | 120 | 100 |"
        pages = {str(i): {"context": table} for i in range(3)}
        page, trace = bundle(
            "What was revenue percentage growth from 2020 to 2021?", pages
        )
        result = rules(page, trace)
        self.assertEqual(result["prediction"], 0.2)
        self.assertEqual(result["citations"][0]["source"], "text_0")
