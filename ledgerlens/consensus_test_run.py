"""Frozen, expanded-context public comparison. Reuses both archived stages."""

import argparse
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .consensus import CACHE, Cases, broaden, cell_view, solve, switch
from .data import FINQA, LOCAL, artifact, load
from .reader import client, numbered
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
from .review import choose
from .review_metrics import cost, materialize
from .run import LIVE_SYSTEMS
from .second_pass import DECISIONS

RECORDS = Path("docs/consensus-decisions.jsonl")


def generate(groups, pages, *, offline):
    CACHE.mkdir(exist_ok=True)
    cases = Cases(json.loads(artifact(FINQA, "train.json").read_text()))
    runtime = None if offline else client(24)

    def one_question(group):
        page = pages[group[0]["qid"]][0]
        return [
            dict(solve(row, page, cases, runtime, wide=True), system=row["system"])
            for row in group
        ]

    results = []
    with ThreadPoolExecutor(max_workers=24) as pool:
        for i, batch in enumerate(pool.map(one_question, groups.values()), 1):
            results.extend(batch)
            if i % 200 == 0:
                print(f"{i}/{len(groups)} complete", flush=True)
    if offline:
        with (LOCAL / RECORDS.name).open() as stream:
            for old, new in zip(map(json.loads, stream), results, strict=True):
                if any(old[k] != new[k] for k in old):
                    raise ValueError("Cached responses do not reproduce the run")
    (LOCAL / RECORDS.name).write_text("".join(json.dumps(d) + "\n" for d in results))
    return results


def validate_decision(row, decision, evidence):
    steps = decision["steps"]
    candidate = decision["candidate"]
    if candidate is None and steps:
        raise ValueError("Unexpected steps for empty proposal")
    if candidate is not None:
        view = cell_view(evidence, row["question"], frozen=True)
        refs = {
            key: value
            for key, value in numbered(evidence)[1].items()
            if f"{{{key}}}" in view
        }
        choose(json.dumps(steps), refs, evidence)
    disputed = candidate is not None and candidate != row["prediction"]
    if len(decision["calls"]) != 1 + int(disputed):
        raise ValueError("Wrong number of model calls")
    verdict = decision["verdict"]
    changed = switch(verdict, steps)
    if not changed and verdict not in (
        ("retain", "incomplete") if disputed else ("not-needed",)
    ):
        raise ValueError("Invalid recorded verdict")
    if changed and not disputed:
        raise ValueError("Switch without dispute")
    if decision["prediction"] != (candidate if changed else row["prediction"]):
        raise ValueError("Selection contradicts recorded verdict")


def selected_row(row, decision, page, prices=(5.50, 27.50)):
    if (
        decision["qid"] != row["qid"]
        or decision["system"] != row["system"]
        or not decision["wide"]
    ):
        raise ValueError("Wrong trace")
    other = dict(
        broaden(row, page),
        prediction=decision["candidate"],
        raw=json.dumps(decision["steps"]),
    )
    validate_decision(row, decision, other["evidence"])
    updated = dict(other if decision["prediction"] != row["prediction"] else row)
    for call in decision["calls"]:
        updated["total_ms"] += call["ms"]
        updated["usd"] += cost(call["usage"], prices)
        updated["input_tokens"] += call["usage"]["inputTokens"]
        updated["output_tokens"] += call["usage"]["outputTokens"]
    return updated, other


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--audit-cache", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--from-local", action="store_true")
    parser.add_argument("--prices", nargs=2, type=float, default=[5.50, 27.50])
    args = parser.parse_args()
    if Path("/sys/class/dmi/id/sys_vendor").read_text().strip() != "Amazon EC2":
        parser.error("Run only on EC2")
    queries, labels = load("test")
    pages = {qid: (page, q) for qid, page, q in queries}
    groups = defaultdict(list)
    executor = official_executor()
    archive = LOCAL / ARCHIVE.name if args.from_local else ARCHIVE
    reviews_path = LOCAL / DECISIONS.name if args.from_local else DECISIONS
    with archive.open() as traces, reviews_path.open() as reviews:
        for entry, decision in zip(
            map(json.loads, traces), map(json.loads, reviews), strict=True
        ):
            if entry["system"] != decision["system"]:
                raise ValueError("Mismatched review")
            qid = entry["qid"]
            page, q = pages[qid]
            row = materialize(restore(entry, page, q), page, decision, args.prices)
            verify_row(row, page, executor)
            groups[qid].append(row)
    if groups.keys() != pages.keys() or any(
        Counter(r["system"] for r in group) != Counter(LIVE_SYSTEMS)
        for group in groups.values()
    ):
        raise ValueError("Incomplete comparison")
    if args.live or args.audit_cache:
        decisions = generate(groups, pages, offline=args.audit_cache)
    else:
        with (LOCAL / RECORDS.name if args.from_local else RECORDS).open() as stream:
            decisions = list(map(json.loads, stream))
    base = [r for group in groups.values() for r in group]
    rows, control = [], {}
    unique = {}
    for row, decision in zip(base, decisions, strict=True):
        qid = row["qid"]
        page = pages[qid][0]
        updated, other = selected_row(row, decision, page, args.prices)
        verify_row(other, page, executor)
        prior = control.setdefault(qid, dict(other, system="independent"))
        if prior["raw"] != other["raw"] or prior["prediction"] != other["prediction"]:
            raise ValueError("Independent program varied by system")
        for call in decision["calls"]:
            unique[call["key"]] = cost(call["usage"], args.prices)
        rows.append(updated)
    result = report(
        rows,
        leaderboard() if args.refresh else BOARD,
        args.prices,
        prefix="consensus-",
    )
    result["budget"] = (
        "Archived reviewed inputs plus all excerpt rows with period projection; adjudicator sees full excerpt"
    )
    if args.from_local:
        result["budget"] = result["budget"].replace("Archived", "Local")
    for metrics in result["systems"].values():
        # Selected-program context is not a retrieval recall measurement.
        for name in ("all_gold", "recall", "retrieval_ms_p50_p95"):
            metrics.pop(name)
    result["incremental_unique_usd"] = math.fsum(unique.values())
    result["unique_requests"] = len(unique)
    result["independent_correct"] = sum(
        r["prediction"] == labels[k][1] for k, r in control.items()
    )
    graph = [r for r in rows if r["system"] == "graph"]
    result["graph_vs"]["independent"] = paired(
        graph + list(control.values()), labels, "independent"
    )
    previous = [dict(r, system="previous") for r in base if r["system"] == "graph"]
    result["graph_vs"]["previous"] = paired(graph + previous, labels, "previous")
    output = json.dumps(result, indent=2)
    (LOCAL / "consensus-report.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
