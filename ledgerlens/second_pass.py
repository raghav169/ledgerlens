"""A separate benchmark over frozen first-pass records, never their gold labels."""

import argparse
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tokenizers import Tokenizer

from .data import LOCAL, artifact, load
from .data import MODEL as EMBEDDER
from .reader import client
from .report import (
    ARCHIVE,
    BOARD,
    leaderboard,
    official_executor,
    paired,
    report,
    restore,
    verify_row,
)
from .review import expand, review
from .review_metrics import cost, materialize
from .run import LIVE_SYSTEMS

DECISIONS = Path("docs/review-decisions.jsonl")


def run_review(groups, pages):
    bedrock = client(24)
    tokenizer = Tokenizer.from_file(str(artifact(EMBEDDER, "tokenizer.json")))
    (LOCAL / "reviews").mkdir(exist_ok=True)

    def evaluate(group):
        decisions = []
        for row in group:
            page = pages[row["qid"]][0]
            extra = expand(row, page, tokenizer)
            decision = review(row, page, extra, bedrock)
            decision["system"] = row["system"]
            decision.pop("citations", None)
            decision.pop("error", None)
            decisions.append(decision)
        return decisions

    # Group by question so identical requests across methods share a checkpoint.
    with ThreadPoolExecutor(max_workers=24) as pool:
        results = []
        for i, decisions in enumerate(pool.map(evaluate, groups.values()), 1):
            results.extend(decisions)
            if i % 200 == 0:
                print(f"Reviewed {i}/{len(groups)} questions", flush=True)
    (LOCAL / DECISIONS.name).write_text("".join(json.dumps(d) + "\n" for d in results))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live", action="store_true", help="Paid second pass over frozen predictions"
    )
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--from-local", action="store_true")
    parser.add_argument("--prices", type=float, nargs=2, default=[5.50, 27.50])
    args = parser.parse_args()
    if Path("/sys/class/dmi/id/sys_vendor").read_text().strip() != "Amazon EC2":
        parser.error("Run on EC2")
    queries, labels = load("test")
    pages = {qid: (page, q) for qid, page, q in queries}
    groups = defaultdict(list)
    executor = official_executor()
    archive = LOCAL / ARCHIVE.name if args.from_local else ARCHIVE
    with archive.open() as stream:
        for record in map(json.loads, stream):
            qid = record["qid"]
            row = restore(record, *pages[qid])
            verify_row(row, pages[qid][0], executor)
            groups[qid].append(row)
    if groups.keys() != pages.keys() or any(
        Counter(r["system"] for r in group) != Counter(LIVE_SYSTEMS)
        for group in groups.values()
    ):
        raise ValueError("Incomplete first pass")
    if args.live:
        decisions = run_review(groups, pages)
    else:
        with (
            LOCAL / DECISIONS.name if args.from_local else DECISIONS
        ).open() as stream:
            decisions = list(map(json.loads, stream))
    originals = [row for group in groups.values() for row in group]
    rows = []
    for row, decision in zip(originals, decisions, strict=True):
        if row["system"] != decision["system"]:
            raise ValueError("Wrong system")
        rows.append(materialize(row, pages[row["qid"]][0], decision, args.prices))
    result = report(
        rows,
        leaderboard() if args.refresh else BOARD,
        args.prices,
        prefix="reviewed-",
    )
    result["budget"] = {
        "primary": result["budget"],
        "auxiliary": {"limit": 5, "cap": 640},
    }
    unique = {d["request"]: cost(d["usage"], args.prices) for d in decisions}
    result["unique_review_requests"] = len(unique)
    result["estimated_unique_review_usd"] = math.fsum(unique.values())
    result["review_vs_original"] = {}
    result["actions"] = {}
    for system in LIVE_SYSTEMS:
        result["actions"][system] = dict(
            Counter(d["action"] for d in decisions if d["system"] == system)
        )
        comparison = [
            dict(r, system="baseline") for r in originals if r["system"] == system
        ]
        comparison.extend(
            dict(r, system="graph") for r in rows if r["system"] == system
        )
        result["review_vs_original"][system] = paired(comparison, labels, "baseline")
    output = json.dumps(result, indent=2)
    (LOCAL / "second-pass-report.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
