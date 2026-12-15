import unittest

from ledgerlens.reader import numbered
from ledgerlens.review import audit_context, choose


class ReviewTests(unittest.TestCase):
    def test_legacy_draft_rebinds_ids_without_accepting_new_literal_proposals(self):
        original = {"table_2": "sales 20", "text_3": "cost 10"}
        evidence = original | {"table_1": "fees 3"}
        refs = numbered(original)[1]
        raw = '[["divide","N1","text_3:10"]]'
        self.assertEqual(
            choose(raw, refs, evidence, retained=True), [["divide", "N2", "text_3:10"]]
        )
        with self.assertRaises(ValueError):
            choose(raw, refs, evidence)

    def test_expansion_preserves_existing_operand_identity(self):
        primary = {"table_4": "total 150", "text_8": "paid 30"}
        context, refs = audit_context(primary, {"table_1": "fees 25"})
        self.assertTrue(context.startswith(numbered(primary)[0]))
        self.assertEqual(refs["N2"], ("text_8", (5, 7)))
        self.assertEqual(refs["N3"], ("table_1", (5, 7)))
        steps = choose(
            '<program>[["divide","N3","N1"]]</program>',
            refs,
            primary | {"table_1": "fees 25"},
        )
        self.assertEqual(steps, [["divide", "N1", "N2"]])

    def test_reject_unknown_or_ambiguous_replacement(self):
        for raw in [
            '<program>[["divide","N4","N1"]]</program>',
            "<program>[]</program><program>[]</program>",
        ]:
            with self.assertRaises(ValueError):
                choose(raw, {"N1": ("table_1", (0, 2))}, {"table_1": "10"})
