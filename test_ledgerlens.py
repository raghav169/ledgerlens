import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from ledgerlens.data import digest, snapshot
from ledgerlens.graph import FilingExtractor
from ledgerlens.reader import MODEL, answer, execute, numbered, parse_steps
from ledgerlens.report import compact, compare, official_program, restore
from ledgerlens.retrieval import rank
from ledgerlens.review_metrics import materialize
from ledgerlens.run import summarize


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.record = {
            "id": "ABC/page.pdf-1",
            "pre_text": ["margin was 30%"],
            "post_text": [],
            "table": [["debt", "amount"], ["thereafter", "30"], ["total", "120"]],
            "qa": {"gold_inds": {"table_2": "hidden"}},
            "table_retrieved": ["hidden"],
        }
        self.page = snapshot(self.record)
        docs = self.page.evidence()
        self.trace = {
            "qid": self.record["id"],
            "question": "What portion is due thereafter?",
            "evidence": docs,
            "revision": self.page.key,
            "page": self.page.name,
            "digests": {k: digest(v) for k, v in docs.items()},
            "paths": {k: [self.page.name, k] for k in docs},
            "retrieval_ms": 3,
            "system": "dense",
        }

    def test_snapshot_excludes_annotations(self):
        self.assertNotIn("hidden", self.page.text)
        self.record["qa"] = {"program": "changed"}
        self.assertEqual(self.page, snapshot(self.record))
        self.record["table"][1][1] = "40"
        self.assertNotEqual(self.page.key, snapshot(self.record).key)

    def test_schedule_edges_recover_low_similarity_denominator(self):
        document = SimpleNamespace(
            metadata={"page": self.page.name}, text=self.page.text
        )
        extraction = asyncio.run(FilingExtractor().extract(document))
        links = {
            e.properties["key"]: (e.type, e.properties["years"], [])
            for e in extraction.relations
            if "key" in e.properties
        }
        self.assertEqual(links["table_2"][0], "HAS_TOTAL")
        self.assertEqual(links["table_1"][0], "HAS_TAIL")
        docs = self.page.evidence()
        docs.update({f"extra_{i}": f"principal {i}" for i in range(5)})
        q = "principal ratio"
        vectors = {v: np.array([0.50]) for v in docs.values()}
        vectors[q] = vectors[docs["table_1"]] = np.array([1.0])
        vectors[docs["table_2"]] = np.array([0.25])
        self.assertNotIn("table_2", rank("fusion", q, docs, vectors)[:5])
        self.assertIn("table_2", rank("graph", q, docs, vectors, links)[:5])

    def test_duplicate_percentage_preserves_selected_typography(self):
        page = snapshot(dict(self.record, pre_text=["first 30%, then 30 %"]))
        text = page.evidence()["text_0"]
        trace = dict(
            self.trace,
            revision=page.key,
            evidence={"text_0": text},
            digests={"text_0": digest(text)},
        )
        value, citations = execute([["multiply", "N2", "one"]], trace, page)
        self.assertEqual(value, 0.3)
        self.assertEqual(citations[0]["literal"], "30 %")
        self.assertEqual(citations[0]["spans"], [(text.rindex("30"), len(text))])

    def test_numeric_grounding_and_spans(self):
        result, cites = execute(
            [["divide", "table_1:30", "table_2:120"]], self.trace, self.page
        )
        self.assertEqual(result, 0.25)
        for cite in cites:
            start, end = cite["spans"][0]
            self.assertEqual(
                self.trace["evidence"][cite["source"]][start:end], cite["literal"]
            )
        for ref in ["table_2:12", "table_1:120", "text_0:30", "table_8:30", "#0"]:
            with self.assertRaises(ValueError):
                execute([["multiply", ref, "one"]], self.trace, self.page)
        self.trace["digests"]["table_1"] = "tampered"
        with self.assertRaises(ValueError):
            execute([["multiply", "table_1:30", "one"]], self.trace, self.page)

    def test_program_replays_exact_source_spans_even_when_rank_order_changes(self):
        text, _ = numbered(self.trace["evidence"])
        self.assertIn("30{N1}", text)
        self.assertIn("120{N2}", text)
        self.trace["evidence"] = dict(reversed(self.trace["evidence"].items()))
        raw = '<program>[["divide","N1","N2"]]</program>'
        result, cites = execute(parse_steps(raw), self.trace, self.page)
        self.assertEqual(result, 0.25)
        self.assertEqual([c["source"] for c in cites], ["table_1", "table_2"])
        with self.assertRaises(ValueError):
            parse_steps(raw + raw)
        with self.assertRaises(ValueError):
            execute([["divide", "N1", "N99"]], self.trace, self.page)

    def test_prose_does_not_invalidate_one_unambiguous_program(self):
        steps = [["multiply", "N3", "one"]]
        raw = '[["multiply","N3","one"]]\nA percentage.'
        self.assertEqual(parse_steps(raw), steps)
        self.assertEqual(execute(steps, self.trace, self.page)[0], 0.3)
        with self.assertRaises(ValueError):
            parse_steps(raw + raw)

    def test_archive_replays_without_model_prose_or_source_text(self):
        row = dict(
            self.trace,
            raw='<program>[["divide","N1","N2"]]</program>',
            prediction=0.25,
            input_tokens=42,
            output_tokens=12,
            usd=0.1,
            total_ms=100,
            model=MODEL,
        )
        record = compact(row)
        self.assertNotIn("evidence", record)
        self.assertNotIn("raw", record)
        replay = restore(record, self.page, row["question"])
        steps = parse_steps(replay["raw"])
        result, citations = execute(steps, replay, self.page)
        self.assertEqual(result, row["prediction"])
        self.assertEqual(
            official_program(steps, citations), ["divide(", "30", "120", ")", "EOF"]
        )
        record["keys"].pop()
        with self.assertRaises(ValueError):
            restore(record, self.page, row["question"])

    def test_leaderboard_gap_is_based_on_actual_denominator(self):
        for count, target in ((1050, 793), (1147, 866)):
            result = compare(100 * 700 / count, [75.43, 69.83], count)
            self.assertEqual(
                result["more_correct_to_pass_displayed_leader"], target - 700
            )

    def test_review_rebinds_kept_operand_and_charges_both_calls(self):
        row = dict(
            self.trace,
            evidence={"table_2": self.trace["evidence"]["table_2"]},
            raw='[["multiply","N1","one"]]',
            prediction=120,
            total_ms=500,
            input_tokens=100,
            output_tokens=10,
            usd=0.001,
        )
        decision = {
            "action": "keep",
            "qid": row["qid"],
            "extra": ["table_1"],
            "prediction": 120,
            "ms": 110,
            "usage": {"inputTokens": 100, "outputTokens": 20},
        }
        updated = materialize(row, self.page, decision)
        result, cites = execute(parse_steps(updated["raw"]), updated, self.page)
        self.assertEqual((result, cites[0]["source"]), (120, "table_2"))
        self.assertEqual(updated["total_ms"], 610)
        self.assertAlmostEqual(updated["usd"], 0.0021)
        with self.assertRaises(ValueError):
            materialize(row, self.page, dict(decision, prediction=30))

    def test_reader_replay_and_failure_denominator(self):
        mock = Mock()
        response = {
            "usage": {"inputTokens": 10, "outputTokens": 30},
            "stopReason": "end_turn",
            "output": {
                "message": {
                    "content": [{"text": '[["divide","table_1:30","table_2:120"]]'}]
                }
            },
        }
        mock.converse.return_value = response
        success = answer(mock, self.trace, self.page)
        self.assertEqual(success["prediction"], 0.25)
        response["output"]["message"]["content"][0]["text"] = "[]"
        failed = answer(mock, dict(self.trace, qid="second"), self.page)
        gold = ({"table_1", "table_2"}, 0.25)
        stats = summarize(
            [dict(r, usd=0.1) for r in [failed, success]],
            {self.trace["qid"]: gold, "second": gold},
        )
        self.assertEqual(stats["dense"]["accuracy"], 0.5)
        self.assertEqual(stats["dense"]["invalid"], 1)
