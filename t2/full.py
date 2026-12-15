"""Local retrieval evaluation only. The archive is not a submission schema."""

import asyncio
import json
from pathlib import Path

import numpy as np

from ledgerlens.data import digest
from t2.corpus import REV, ROOT, SIZES, corpus
from t2.graph import read_graph
from t2.pilot import channels


def rank(pool, texts, links):
    pages = list(pool.values())
    ids = np.array(list(pool))
    rankings = {name: [] for name in ("bm25", "bm25_metadata", "bm25_graph")}
    for start in range(0, len(texts), 2000):
        lexical, boost, features = channels(pages, texts[start : start + 2000], links)
        for name, scores in zip(
            rankings,
            (lexical, lexical * boost, lexical * boost * features),
            strict=True,
        ):
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite ranking")
            top = np.argsort(-scores, axis=1, kind="stable")[:, :3]
            rankings[name].extend(ids[top].tolist())
    return rankings


def summarize(hits):
    n = len(hits)
    counts = [hits.count(i) for i in (1, 2, 3)]
    return {
        "n": n,
        "by_rank": counts,
        "recall3": sum(counts) / n,
        "mrr3": sum(c / r for r, c in enumerate(counts, 1)) / n,
    }


def score(archive, queries, pool):
    if archive.keys() != queries.keys():
        raise ValueError("Missing or extra query IDs")
    hits = {}
    for key, (_, target, split) in queries.items():
        top = archive[key]
        if len(top) != 3 or len(set(top)) != 3 or not set(top) <= pool.keys():
            raise ValueError("Expected three distinct in-pool contexts")
        rank_index = top.index(target) + 1 if target in top else 0
        for group in {"all", split}:
            hits.setdefault(group, []).append(rank_index)
    return {group: summarize(values) for group, values in sorted(hits.items())}


def run(subset):
    pool, queries = corpus(subset)
    links = asyncio.run(read_graph(pool, subset))
    rankings = rank(pool, [q for q, _, _ in queries.values()], links)
    result = {"pages": len(pool)}
    for name, rows in rankings.items():
        archive = dict(zip(queries, rows, strict=True))
        if subset == "FinQA":
            pilot = json.loads((ROOT / f"{name}.json").read_text())
            dev = {
                key: archive[key]
                for key, (_, _, split) in queries.items()
                if split == "dev"
            }
            if pilot != dev:
                raise ValueError("Frozen pilot rankings changed")
        raw = json.dumps(archive, sort_keys=True)
        (ROOT / f"{subset}-{name}.json").write_text(raw)
        result[name] = {"sha256": digest(raw), **score(archive, queries, pool)}
    return result


if __name__ == "__main__":
    sources = {
        name: digest((Path("t2") / name).read_text())
        for name in ("corpus.py", "full.py", "graph.py", "pilot.py")
    }
    report = {"revision": REV, "sources": sources}
    for subset in SIZES:
        report[subset] = run(subset)
        print(subset, "complete", flush=True)
    (ROOT / "full-report.json").write_text(json.dumps(report, indent=2) + "\n")
