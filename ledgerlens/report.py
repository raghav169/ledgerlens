"""Verify complete FinQA runs and compare execution accuracy to public submissions."""

import argparse
import hashlib
import json
import math
import re
import runpy
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import FINQA, HASHES, LOCAL, digest, load, snapshot
from .reader import CONSTANTS, MODEL, execute, parse_steps
from .run import LIVE_BUDGET, LIVE_SYSTEMS, summarize

BOARD_URL = "https://codalab.lisn.upsaclay.fr/competitions/1846/results/2858"
BOARD = [75.43, 70.00, 69.83, 67.13, 65.48, 62.60, 61.24, 60.48, 53.52]
SCORER_URL = FINQA.removesuffix("dataset/") + "code/evaluate/evaluate.py"
SCORER_HASH = "845cd131cab843eceff256cf6d392978cc470a7da4a80107beb56027fdca5c13"
OLD_URL = "https://raw.githubusercontent.com/czyssrs/FinQA/b2eaa7156acb7d12fecc7386b92dd4bf82f9cc52/dataset/test.json"
OLD_HASH = "7676262f3e0ba095af272607b52080e4d0ef4215a0b2bad71061b73c29357494"
ARCHIVE = Path("docs/finqa-run.jsonl")


def historical_ids(pages, labels):
    path = LOCAL / "finqa-2022-05-11.json"
    if not path.exists():
        with urllib.request.urlopen(OLD_URL, timeout=60) as response:
            path.write_bytes(response.read())
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != OLD_HASH:
        raise ValueError("Historical dataset checksum mismatch")
    ids = set()
    for item in json.loads(raw):
        qid = item["id"]
        if (
            pages[qid] != (snapshot(item), item["qa"]["question"])
            or labels[qid][1] != item["qa"]["exe_ans"]
        ):
            raise ValueError("Historical source, question or answer differs")
        ids.add(qid)
    if len(ids) != 1050:
        raise ValueError("Incomplete historical data")
    return ids


def compact(row):
    """Keep the evidence addresses, not transcripts, questions or model prose."""
    fields = (
        "qid",
        "system",
        "revision",
        "model",
        "prediction",
        "input_tokens",
        "output_tokens",
        "usd",
        "retrieval_ms",
        "total_ms",
    )
    record = {k: row[k] for k in fields}
    record["steps"] = parse_steps(row["raw"]) if row["prediction"] is not None else []
    record["keys"] = list(row["evidence"])
    record["evidence_hash"] = digest(json.dumps(row["evidence"]))
    if row["system"] == "graph":
        record["paths"] = {k: path[1:-1] for k, path in row["paths"].items()}
    return record


def restore(record, page, question):
    sources = page.evidence()
    evidence = {k: sources[k] for k in record["keys"]}
    if digest(json.dumps(evidence)) != record["evidence_hash"]:
        raise ValueError(f"Archived evidence mismatch: {record['qid']}")
    paths = {
        k: [page.name, *record.get("paths", {}).get(k, ["retrieved"]), k]
        for k in evidence
    }
    return dict(
        record,
        page=page.name,
        question=question,
        evidence=evidence,
        raw=json.dumps(record["steps"]),
        paths=paths,
        digests={k: digest(v) for k, v in evidence.items()},
        error="No valid recorded program",
    )


def leaderboard():
    with urllib.request.urlopen(BOARD_URL, timeout=20) as response:
        html = response.read().decode()
    scores = re.findall(r'<td\b[^>]*name=["\']?Exe_acc["\']?[^>]*>\s*([\d.]+)', html)
    if not scores:
        raise ValueError("No execution accuracy column found in CodaLab results")
    return sorted(map(float, scores), reverse=True)


def official_executor():
    path = LOCAL / "finqa_evaluate.py"
    if not path.exists():
        with urllib.request.urlopen(SCORER_URL, timeout=30) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCORER_HASH:
        raise ValueError("FinQA scorer checksum mismatch")
    return runpy.run_path(str(path))["eval_program"]


def official_program(steps, citations):
    # Translate grounded references into FinQA tokens, never using gold programs.
    cited = iter(citations)
    tokens = []
    for op, left, right in steps:
        tokens.append(op + "(")
        for arg in (left, right):
            if arg in CONSTANTS:
                tokens.append(
                    "const_m1" if arg == "minus_one" else f"const_{CONSTANTS[arg]}"
                )
            elif arg.startswith("#"):
                tokens.append(arg)
            else:
                tokens.append(next(cited)["literal"].replace(" ", ""))
        tokens.append(")")
    return [*tokens, "EOF"]


def verify_row(row, page, evaluator):
    if row["model"] != MODEL or row["revision"] != page.key or row["page"] != page.name:
        raise ValueError(f"Source or model mismatch: {row['qid']}")
    sources = page.evidence()
    for key, text in row["evidence"].items():
        if text != sources[key] or digest(text) != row["digests"][key]:
            raise ValueError(f"Evidence mismatch: {row['qid']}")
    if row["prediction"] is None:
        return ["EOF"]
    steps = parse_steps(row["raw"])
    result, citations = execute(steps, row, page)
    program = official_program(steps, citations)
    invalid, upstream = evaluator(program, json.loads(page.text)["table"])
    if invalid or result != upstream or result != row["prediction"]:
        raise ValueError(f"Execution disagreement: {row['qid']}")
    return program


def paired(rows, labels, baseline):
    results = defaultdict(dict)
    for row in rows:
        qid = row["qid"]
        results[row["system"]][qid] = int(row["prediction"] == labels[qid][1])
    groups = defaultdict(list)
    for row in rows:
        if row["system"] == "graph":
            qid = row["qid"]
            groups[row["revision"]].append(
                results["graph"][qid] - results[baseline][qid]
            )
    totals = np.array([[sum(d), len(d)] for d in groups.values()])
    rng = np.random.default_rng(42)
    samples = rng.integers(len(totals), size=(5000, len(totals)))
    deltas, sizes = totals[samples].sum(axis=1).T
    differences = [v for group in groups.values() for v in group]
    return {
        "wins": differences.count(1),
        "losses": differences.count(-1),
        "delta_pp": 100 * sum(differences) / len(differences),
        "cluster_ci95_pp": np.percentile(100 * deltas / sizes, [2.5, 97.5]).tolist(),
    }


def compare(score, board, count):
    # Scores on the board are rounded percentages; target strictly above display.
    above = [s for s in board if s > round(score, 2)]
    return {
        "listed_scores_above": len(above),
        "leader_gap_pp": round(board[0] - score, 3),
        "more_correct_to_pass_displayed_leader": max(
            0, math.floor(board[0] * count / 100) + 1 - round(score * count / 100)
        ),
    }


def report(rows, board, prices, *, prefix=""):
    queries, labels = load("test")
    pages = {qid: (page, question) for qid, page, question in queries}
    expected = {(qid, system) for qid in pages for system in LIVE_SYSTEMS}
    actual = {(r["qid"], r["system"]) for r in rows}
    if actual != expected or len(rows) != len(expected) or len(pages) != 1147:
        raise ValueError(
            "Refusing leaderboard comparison: incomplete or duplicate public test"
        )
    evaluator = official_executor()
    historical = historical_ids(pages, labels)
    programs = defaultdict(list)
    for row in rows:
        page, question = pages[row["qid"]]
        if question != row["question"]:
            raise ValueError("Question mismatch")
        cost = (
            row["input_tokens"] * prices[0] + row["output_tokens"] * prices[1]
        ) / 1e6
        if not math.isclose(row["usd"], cost):
            raise ValueError("Price mismatch")
        pred = verify_row(row, page, evaluator)
        programs[row["system"]].append({"id": row["qid"], "predicted": pred})
    for system, data in programs.items():
        (LOCAL / f"{prefix}{system}-programs.json").write_text(json.dumps(data))
    scores = summarize(rows, labels)
    for metrics in scores.values():
        metrics.update(compare(metrics["accuracy"] * 100, board, len(pages)))
    older = {}
    for system in LIVE_SYSTEMS:
        correct = sum(
            r["prediction"] == labels[r["qid"]][1]
            for r in rows
            if r["system"] == system and r["qid"] in historical
        )
        percentage = 100 * correct / len(historical)
        older[system] = {
            "correct": correct,
            "n": len(historical),
            "percent": percentage,
            **compare(percentage, board, len(historical)),
        }
    return {
        "public_test_sha256": HASHES["test.json"],
        "executor_sha256": SCORER_HASH,
        "model": MODEL,
        "prices_per_million": prices,
        "budget": LIVE_BUDGET,
        "board_url": BOARD_URL,
        "listed_execution_percent": board,
        "systems": scores,
        "historical_subset_2022_05_11": older,
        "graph_vs": {s: paired(rows, labels, s) for s in LIVE_SYSTEMS if s != "graph"},
        "estimated_reader_usd": math.fsum(r["usd"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refresh", action="store_true", help="Read the current public leaderboard"
    )
    parser.add_argument("--prices", nargs=2, type=float, default=[5.50, 27.50])
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Rescore the published run without Bedrock",
    )
    args = parser.parse_args()
    board = leaderboard() if args.refresh else BOARD
    live_path = LOCAL / "test-1147-answers.jsonl"
    replay = args.replay or (args.refresh and not live_path.exists())
    if replay:
        queries, _ = load("test")
        pages = {qid: (page, q) for qid, page, q in queries}
        with ARCHIVE.open() as stream:
            rows = [restore(r, *pages[r["qid"]]) for r in map(json.loads, stream)]
    else:
        with live_path.open() as stream:
            rows = list(map(json.loads, stream))
    result = report(rows, board, args.prices)
    if not replay:
        with (LOCAL / "finqa-run.jsonl").open("w") as stream:
            for row in rows:
                print(json.dumps(compact(row), separators=(",", ":")), file=stream)
    output = json.dumps(result, indent=2)
    target = "replayed-report.json" if replay else "test-report.json"
    (LOCAL / target).write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
