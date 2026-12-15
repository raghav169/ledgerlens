import asyncio
import json
import math
import re
from collections import Counter, defaultdict

import numpy as np

from ledgerlens.data import MODEL, digest
from ledgerlens.graph import YEAR
from t2.corpus import REV, ROOT, dense, header, load
from t2.graph import read_graph


def tokens(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.lower())
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text)


def bm25(docs, queries):
    postings = defaultdict(list)
    lengths = []
    for i, doc in enumerate(docs):
        counts = Counter(tokens(doc))
        lengths.append(counts.total())
        for term, freq in counts.items():
            postings[term].append((i, freq))
    norm = 1.5 * (0.25 + 0.75 * np.array(lengths) / max(1, np.mean(lengths)))
    scores = np.zeros((len(queries), len(docs)))
    for term in sorted({t for query in queries for t in query} & postings.keys()):
        ids, freq = np.array(postings[term]).T
        idf = math.log((len(docs) + 1) / (len(ids) + 0.5))
        weights = idf * 2.5 * freq / (freq + norm[ids])
        for i, query in enumerate(queries):
            if term in query:
                scores[i, ids] += query[term] * weights
    return scores


def reciprocal(scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    return 1 / (61 + np.argsort(order, axis=1))


def evaluate(scores, gold):
    if scores.shape[0] != len(gold) or not np.isfinite(scores).all():
        raise ValueError("Incomplete or invalid scores")
    ranks = np.argsort(-scores, axis=1, kind="stable")[:, :3]
    hits = ranks == gold[:, None]
    return {
        "recall1": float(hits[:, 0].mean()),
        "recall3": float(hits.any(axis=1).mean()),
        "mrr3": float((hits @ np.array([1, 0.5, 1 / 3])).mean()),
    }, ranks


def metadata(pages, questions):
    normalized = [" " + " ".join(tokens(q)) + " " for q in questions]
    years = [set(YEAR.findall(q)) for q in questions]
    boosts = np.ones((len(questions), len(pages)))
    for i, page in enumerate(pages):
        name = " ".join(tokens(page["company_name"]))
        ticker = page["company_symbol"].lower()
        aliases = [f" {name} "]
        if len(ticker) >= 3:
            aliases.append(f" {ticker} ")
        year = str(page["report_year"])
        for j, q in enumerate(normalized):
            if any(alias in q for alias in aliases):
                boosts[j, i] += 0.5
            if year in years[j]:
                boosts[j, i] += 0.1
    return boosts


def channels(pages, questions, links):
    queries = [Counter(tokens(q)) for q in questions]
    lexical = bm25([header(p) + "\n" + p["context"] for p in pages], queries)
    boost = metadata(pages, questions)
    labels = bm25([edge["labels"] for edge in links], queries)
    year_match = np.array(
        [
            [bool(years.intersection(edge["years"])) for edge in links]
            for years in (set(YEAR.findall(q)) for q in questions)
        ]
    )
    strength = labels / np.maximum(1, labels.max(axis=1, keepdims=True))
    features = 1 + 0.15 * strength + 0.05 * year_match
    return lexical, boost, features


def main():
    pool, dev = load()
    pages = list(pool.values())
    questions = [q for q, _ in dev.values()]
    vectors = dense(pages, questions)
    lexical, boost, features = channels(pages, questions, asyncio.run(read_graph(pool)))
    fusion = reciprocal(lexical) + reciprocal(vectors)
    boosted = fusion * boost

    ids = np.array(list(pool))
    positions = {k: i for i, k in enumerate(pool)}
    gold = np.array([positions[k] for _, k in dev.values()])
    report = {"revision": REV, "model": MODEL, "pages": len(pool), "dev": len(dev)}
    for method, scores in {
        "dense": vectors,
        "bm25": lexical,
        "rrf": fusion,
        "metadata": boosted,
        "graph_features": boosted * features,
        "bm25_metadata": lexical * boost,
        "bm25_graph": lexical * boost * features,
        "bm25_labels": lexical * features,
    }.items():
        metrics, ranks = evaluate(scores, gold)
        archive = json.dumps(dict(zip(dev, ids[ranks].tolist())), sort_keys=True)
        (ROOT / f"{method}.json").write_text(archive)
        report[method] = {**metrics, "sha256": digest(archive)}
    output = json.dumps(report, indent=2)
    (ROOT / "dev-report.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
