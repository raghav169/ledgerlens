import argparse
import asyncio
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .data import HASHES, LOCAL, digest, encode, encoder, index, load
from .graph import connect, ingest, traverse
from .reader import answer, client
from .retrieval import SYSTEMS, rank, select

LIVE_SYSTEMS = ("dense", "fusion", "siblings", "graph")
LIVE_BUDGET = {"limit": 10, "cap": 1280}


async def retrieve(graph, query, vectors, tokenizer, systems, online=False, **budget):
    qid, page, question = query
    docs = page.evidence()
    runs = []
    for system in systems:
        start = time.perf_counter()
        query_vector = encode([question], tokenizer)[0] if online else vectors[question]
        links = await traverse(graph, page) if system == "graph" else {}
        ranked = rank(system, question, docs, vectors, links, query_vector=query_vector)
        selected = select(ranked, docs, tokenizer, **budget)
        elapsed = time.perf_counter() - start
        paths = {
            k: [page.name, *links[k][2], k]
            if k in links
            else [page.name, "retrieved", k]
            for k in selected
        }
        runs.append(
            {
                "qid": qid,
                "system": system,
                "page": page.name,
                "revision": page.key,
                "question": question,
                "paths": paths,
                "evidence": selected,
                "digests": {k: digest(s) for k, s in selected.items()},
                "retrieval_ms": elapsed * 1000,
            }
        )
    return runs


def summarize(rows, labels):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["system"]].append(row)
    result = {}
    for system, runs in grouped.items():
        hits = sum(labels[r["qid"]][0].issubset(r["evidence"]) for r in runs)
        times = [r["retrieval_ms"] for r in runs]
        result[system] = {
            "n": len(runs),
            "all_gold": hits,
            "recall": hits / len(runs),
            "retrieval_ms_p50_p95": np.percentile(times, [50, 95]).tolist(),
        }
        if "prediction" in runs[0]:
            correct = sum(r["prediction"] == labels[r["qid"]][1] for r in runs)
            result[system].update(
                accuracy=correct / len(runs),
                correct=correct,
                invalid=sum(r["prediction"] is None for r in runs),
                usd_per_question=math.fsum(r["usd"] for r in runs) / len(runs),
                total_ms_p50_p95=np.percentile(
                    [r["total_ms"] for r in runs], [50, 95]
                ).tolist(),
            )
    return result


def live(rows, pages, args):
    # Resume only identical inputs, code, dependencies and prices. Retain original timings.
    identity = [HASHES[args.split + ".json"], args.prices, Path("uv.lock").read_text()]
    for name in ("data", "reader", "graph", "retrieval", "run"):
        identity.append(Path(__file__).with_name(name + ".py").read_text())
    identity.extend([r["qid"], r["system"], list(r["digests"].items())] for r in rows)
    directory = LOCAL / digest(json.dumps(identity))
    directory.mkdir(exist_ok=True)
    print(f"Checkpoints: {directory} ({len(rows)} total)", flush=True)
    bedrock = client(args.workers)

    def evaluate(trace):
        key = digest(trace["qid"] + ":" + trace["system"])
        dest = directory / f"{key}.json"
        if dest.exists():
            return json.loads(dest.read_text())
        row = answer(bedrock, trace, pages[trace["qid"]])
        row["usd"] = (
            row["input_tokens"] * args.prices[0] + row["output_tokens"] * args.prices[1]
        ) / 1_000_000
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(row))
        temp.replace(dest)
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = []
        for row in pool.map(evaluate, rows):
            results.append(row)
            if len(results) % 300 == 0:
                print(f"Completed {len(results)}/{len(rows)}", flush=True)
        return results


async def run(args):
    queries, labels = load(args.split)
    queries = queries[: args.limit]
    online = args.live or args.check_archive
    vectors, tokenizer = index(queries, include_queries=not online)
    if online:
        encoder()
    rows = []
    systems = LIVE_SYSTEMS if online else SYSTEMS
    budget = LIVE_BUDGET if online else {}
    async with connect() as graph:
        for page in dict.fromkeys(p for _, p, _ in queries):
            await ingest(graph, page)
        for query in queries:
            rows.extend(
                await retrieve(
                    graph,
                    query,
                    vectors,
                    tokenizer,
                    systems,
                    online=online,
                    **budget,
                )
            )
    if args.check_archive:
        await asyncio.to_thread(check_archive, rows)
        print(f"Matched all {len(rows)} ordered evidence sets")
        print(json.dumps(summarize(rows, labels), indent=2))
        return
    if args.live:
        rows = live(rows, {qid: page for qid, page, _ in queries}, args)
    mode = "answers" if args.live else "retrieval"
    path = LOCAL / f"{args.split}-{len(queries)}-{mode}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(path)
    print(json.dumps(summarize(rows, labels), indent=2))


def check_archive(rows):
    with Path("docs/finqa-run.jsonl").open() as stream:
        for row, old in zip(rows, map(json.loads, stream), strict=True):
            if (
                any(row[k] != old[k] for k in ("qid", "revision", "system"))
                or digest(json.dumps(row["evidence"])) != old["evidence_hash"]
            ):
                raise ValueError("Fresh retrieval differs from archived evidence")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check-archive", action="store_true")
    parser.add_argument(
        "--live", action="store_true", help="Invoke paid Bedrock inference"
    )
    parser.add_argument(
        "--prices", nargs=2, type=float, metavar=("INPUT_USD_M", "OUTPUT_USD_M")
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if Path("/sys/class/dmi/id/sys_vendor").read_text().strip() != "Amazon EC2":
        parser.error("Run on EC2")
    if args.check_archive and (args.live or args.limit or args.split != "test"):
        parser.error("--check-archive requires the full test split without --live")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if not 1 <= args.workers <= 32:
        parser.error("workers must be between 1 and 32")
    if args.live and (
        not args.prices or not all(math.isfinite(p) and p > 0 for p in args.prices)
    ):
        parser.error("provide --prices in USD per million input and output tokens")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
