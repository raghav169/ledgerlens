"""Validate replay and measure paired changes on development data only."""

import json
import math
import random
from collections import Counter

from .data import LOCAL, digest, load
from .report import official_executor, paired, verify_row
from .review import audit_context, choose
from .run import summarize


def cost(usage, prices=(5.50, 27.50)):
    return (prices[0] * usage["inputTokens"] + prices[1] * usage["outputTokens"]) / 1e6


def materialize(row, page, decision, prices=(5.50, 27.50)):
    if decision["qid"] != row["qid"]:
        raise ValueError("Wrong review ID")
    docs = page.evidence()
    extra = {key: docs[key] for key in decision["extra"]}
    if extra.keys() & row["evidence"].keys() or len(extra) > 5:
        raise ValueError("Bad auxiliary evidence")
    action = decision["action"]
    prediction = decision["prediction"]
    raw = row["raw"]
    if action == "replace":
        if prediction is None:
            raise ValueError("Replacement must execute")
        raw = json.dumps(decision["steps"])
    elif action == "abstain":
        if prediction is not None:
            raise ValueError("Abstention must not predict")
        raw = "[]"
    elif action in ("keep", "invalid") and prediction == row["prediction"]:
        # Rebind retained IDs to the same source offsets in the larger context.
        if extra and prediction is not None:
            _, refs = audit_context(row["evidence"], {})
            raw = json.dumps(choose(raw, refs, row["evidence"] | extra, retained=True))
    else:
        raise ValueError("Invalid review decision")
    usage = decision["usage"]
    return dict(
        row,
        raw=raw,
        prediction=prediction,
        evidence=row["evidence"] | extra,
        digests=row["digests"] | {k: digest(v) for k, v in extra.items()},
        paths=row["paths"] | {k: [page.name, "auxiliary", k] for k in extra},
        total_ms=row["total_ms"] + decision["ms"],
        input_tokens=row["input_tokens"] + usage["inputTokens"],
        output_tokens=row["output_tokens"] + usage["outputTokens"],
        usd=row["usd"] + cost(usage, prices),
    )


def measure(rows, labels):
    return {
        "n": len(rows),
        "correct": sum(r["prediction"] == labels[r["qid"]][1] for r in rows),
        "abstentions": sum(r["prediction"] is None for r in rows),
        "reader_usd": math.fsum(r["usd"] for r in rows),
    }


def main():
    queries, labels = load("dev")
    pages = {qid: page for qid, page, _ in queries}
    pilot = set(random.Random(42).sample(list(pages), 120))
    with (LOCAL / "dev-883-answers.jsonl").open() as stream:
        original = list(map(json.loads, stream))
    with (LOCAL / "dev-883-answers-review.jsonl").open() as stream:
        decisions = list(map(json.loads, stream))
    baseline = [dict(r, system="baseline") for r in original if r["system"] == "graph"]
    if len(baseline) != len(pages) or {r["qid"] for r in baseline} != pages.keys():
        raise ValueError("Missing baseline questions")
    executor = official_executor()
    for row in baseline:
        verify_row(row, pages[row["qid"]], executor)
    result = {"first_pass": summarize(original, labels)}
    for mode in ("fixed", "expanded"):
        reviewed = []
        for row, item in zip(baseline, decisions, strict=True):
            page = pages[row["qid"]]
            if item["baseline"] != row["prediction"] or (
                mode == "fixed" and item[mode]["extra"]
            ):
                raise ValueError("Changed comparison")
            updated = materialize(row, page, item[mode])
            updated["system"] = "graph"
            verify_row(updated, page, executor)
            reviewed.append(updated)
        result[mode] = {
            "actions": dict(Counter(item[mode]["action"] for item in decisions))
        }
        for name, ids in (
            ("pilot", pilot),
            ("other", pages.keys() - pilot),
            ("all", pages.keys()),
        ):
            before = [r for r in baseline if r["qid"] in ids]
            after = [r for r in reviewed if r["qid"] in ids]
            result[mode][name] = {
                "before": measure(before, labels),
                "after": measure(after, labels),
                **paired(before + after, labels, "baseline"),
            }
    result["pass"] = result["expanded"]["other"]["delta_pp"] >= 2
    output = json.dumps(result, indent=2)
    (LOCAL / "dev-review-report.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
