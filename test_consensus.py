import unittest

from ledgerlens.consensus import Cases, cell_view, reconcile, switch
from ledgerlens.consensus_test_run import validate_decision
from ledgerlens.judge_dev import blind_switch, render
from ledgerlens.reader import numbered


class ConsensusTests(unittest.TestCase):
    def test_range_keeps_intermediate_column_without_renumbering(self):
        evidence = {"table_1": "sales | 2016: 1 | 2017: 2 | 2018: 3"}
        for question in ("sales 2016-2018", "sales 2016 - 18", "sales 2016\u20132018"):
            self.assertIn("2017: 2{N2}", cell_view(evidence, question))

    def test_blind_verdict_requires_correct_side_and_cited_operand(self):
        steps = [["divide", "N2", "N1"]]
        self.assertTrue(blind_switch("PICK A N2", True, steps))
        for raw in ("PICK B N2", "PICK A N8", "PICK B N1\nPICK A N2", "ABSTAIN"):
            self.assertFalse(blind_switch(raw, True, steps))
        evidence = {"table_1": "sales | 2017: 2 | 2018: 3"}
        view = render(steps, 1.5, evidence, numbered(evidence)[1])
        self.assertIn('"column": "2018"', view)
        self.assertIn('"result": 1.5', view)

    def test_archive_refuses_uncited_or_contradictory_switch(self):
        evidence = {"table_1": "sales | 2018: 2 | 2019: 3 | 2020: 4"}
        base = {"question": "sales in 2019", "prediction": 2}
        record = {
            "steps": [["multiply", "N2", "one"]],
            "candidate": 3,
            "prediction": 3,
            "verdict": "SWITCH N2",
            "calls": [{}, {}],
        }
        validate_decision(base, record, evidence)
        for verdict in ("retain", "SWITCH N3", "incomplete"):
            with self.assertRaises(ValueError):
                validate_decision(base, dict(record, verdict=verdict), evidence)
        with self.assertRaises(ValueError):
            validate_decision(base, dict(record, steps=[["add", "N2", "N1"]]), evidence)

    def test_cell_projection_preserves_source_ids(self):
        evidence = {"table_2": "metric: sales | 2018: 88 | 2019: 91 | 2020: 100"}
        view = cell_view(evidence, "sales in 2019")
        self.assertIn("2019: 91{N2}", view)
        self.assertNotIn("88{N1}", view)
        self.assertIn("sales", view)
        self.assertIn("2018: 88{N1}", cell_view(evidence, "growth in 2019"))
        self.assertIn("2020: 100{N3}", cell_view(evidence, "average sales"))

    def test_cases_exclude_same_page_and_strip_operands(self):
        cases = Cases(
            [
                {
                    "id": f"{name}-1",
                    "qa": {
                        "question": "sales growth in 2012",
                        "program": f"{op}(4567, 45), divide(#0, 45)",
                    },
                }
                for name, op in [("a", "add"), ("b", "subtract")]
            ]
        )
        hints = cases.hints("sales growth in 2020", "a")
        self.assertIn("subtract", hints)
        self.assertNotIn("add", hints)
        self.assertNotIn("4567", hints)

    def test_invalid_choice_cannot_override_a_valid_program(self):
        self.assertEqual(reconcile(3, 4, "neither"), 3)
        self.assertEqual(reconcile(3, 4, "B"), 4)
        self.assertEqual(reconcile(3, None, "B"), 3)
        steps = [["divide", "N4", "N7"]]
        self.assertTrue(switch("SWITCH N4", steps))
        self.assertFalse(switch("SWITCH N40", steps))
        self.assertFalse(switch("SWITCH N7 or N4", steps))
        self.assertTrue(switch("The denominator is N7.\nSWITCH N7", steps))
        self.assertFalse(switch("KEEP\nSWITCH N7", steps))
        self.assertFalse(switch("SWITCH N7\nnot final", steps))
