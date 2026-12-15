"""Build a self-contained review copy from actual run traces, without credentials."""

import argparse
import json
from pathlib import Path

from .consensus_test_run import RECORDS, selected_row
from .data import LOCAL, load
from .reader import CONSTANTS, execute, parse_steps
from .report import ARCHIVE, restore
from .review_metrics import materialize
from .second_pass import DECISIONS


def case_result(row, page):
    result = {
        "answer": row["prediction"],
        "ms": round(row["total_ms"]),
        "usd": row["usd"],
        "lines": row["evidence"],
        "steps": [],
        "sources": [],
    }
    if row["prediction"] is None:
        result["error"] = row["error"]
        return result
    steps = parse_steps(row["raw"])
    value, citations = execute(steps, row, page)
    if value != row["prediction"]:
        raise ValueError(f"Replay failed for {row['qid']}")
    cites = iter(citations)
    for op, left, right in steps:
        formula = []
        for ref in (left, right):
            if ref in CONSTANTS:
                formula.append(str(CONSTANTS[ref]))
            elif ref.startswith("#"):
                formula.append(f"Step {int(ref[1:]) + 1}")
            else:
                cite = next(cites)
                result["sources"].append(cite)
                formula.append(cite["literal"])
        result["steps"].append([formula[0], op, formula[1]])
    return result


def build(path, split, *, reviewed=False, consensus=False):
    queries, labels = load(split)
    pages = {qid: (page, question) for qid, page, question in queries}
    cases = {}
    decisions = {}
    selections = {}
    if consensus:
        reviewed = True
        with RECORDS.open() as stream:
            selections = {(d["qid"], d["system"]): d for d in map(json.loads, stream)}
    if reviewed:
        with DECISIONS.open() as stream:
            decisions = {(d["qid"], d["system"]): d for d in map(json.loads, stream)}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            qid = row["qid"]
            page, question = pages[qid]
            if "keys" in row:
                row = restore(row, page, question)
            if reviewed:
                decision = decisions.pop((qid, row["system"]))
                row = materialize(row, page, decision)
            if consensus:
                row, _ = selected_row(row, selections.pop((qid, row["system"])), page)
            case = cases.setdefault(
                qid,
                {
                    "id": qid,
                    "question": row["question"],
                    "gold": labels[qid][1],
                    "runs": {},
                },
            )
            case["runs"][row["system"]] = case_result(row, page)
    if not cases or decisions or selections:
        raise ValueError("Missing or unmatched recorded answers")
    template = Path(__file__).with_name("review.html").read_text()
    payload = json.dumps(list(cases.values()), separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    name = f"{split}-audited" if reviewed else split
    if consensus:
        name = f"{split}-consensus"
    output = LOCAL / f"review-{name}.html"
    output.write_text(template.replace("__SPLIT__", name).replace("__CASES__", payload))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewed", action="store_true")
    parser.add_argument("--consensus", action="store_true")
    args = parser.parse_args()
    live = LOCAL / "test-1147-answers.jsonl"
    path = ARCHIVE if args.reviewed or args.consensus or not live.exists() else live
    print(
        build(path, "test", reviewed=args.reviewed, consensus=args.consensus).resolve()
    )
