import math
import re
from collections import Counter

import numpy as np

from .graph import YEAR

SYSTEMS = ("dense", "rrf", "fusion", "siblings", "graph")
MAX_ITEMS = 5
TOKEN_CAP = 768


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def lexical(query, docs):
    terms = set(words(query))
    counts = {k: Counter(words(v)) for k, v in docs.items()}
    freq = Counter(w for c in counts.values() for w in c)
    avg = max(1, sum(c.total() for c in counts.values()) / len(counts))
    scores = {}
    for key, c in counts.items():
        norm = 1.2 * (0.25 + 0.75 * c.total() / avg)
        scores[key] = sum(
            math.log((len(docs) + 1) / (freq[w] + 0.5)) * c[w] * 2.2 / (c[w] + norm)
            for w in sorted(terms & c.keys())
        )
    return scores


def order(scores):
    return sorted(scores, key=lambda k: (-scores[k], k))


def rank(system, query, docs, vectors, links=None, *, query_vector=None):
    matrix = np.stack([vectors[s] for s in docs.values()])
    if query_vector is None:
        query_vector = vectors[query]
    dense = dict(zip(docs, (matrix @ query_vector).tolist()))
    if system == "dense":
        return order(dense)
    lex = lexical(query, docs)
    if system == "rrf":
        fused = Counter()
        for channel in (dense, {k: v for k, v in lex.items() if v > 0}):
            for i, k in enumerate(order(channel), 1):
                fused[k] += 1 / (60 + i)
        return order(fused)

    # A weak lexical hit must not normalize to full confidence.
    scale = max(1.0, max(lex.values()))
    years = set(YEAR.findall(query))
    scores = {
        k: 0.8 * max(0, min(1, dense[k]))
        + 0.2 * lex[k] / scale
        + 0.08 * bool(years.intersection(YEAR.findall(text)))
        for k, text in docs.items()
    }
    ranked = order(scores)
    if system == "fusion":
        return ranked
    seeds = ranked[:2]
    if system == "siblings":
        if any(k.startswith("table_") for k in seeds):
            rows = [k for k in ranked if k.startswith("table_")]
            return list(dict.fromkeys(seeds + rows + ranked))
        return ranked
    if system != "graph" or not links:
        raise ValueError("Graph ranking requires live filing relations")

    kinds = {"HAS_ROW", "HAS_TOTAL", "HAS_HEADER", "HAS_TAIL"}
    table_seed = any(links[k][0] in kinds for k in seeds if k in links)
    ratio = re.search(
        r"\b(percent\w*|ratio|share|portion|proportion|total)\b", query.lower()
    )
    before = set()
    if len(years) == 1 and re.search(
        r"growth|change|increase|decrease|decline", query, re.IGNORECASE
    ):
        before = {str(int(next(iter(years))) - 1)}
    for k, (kind, periods, _) in links.items():
        if table_seed and kind in kinds:
            scores[k] += 0.38
            if kind == "HAS_TOTAL" and ratio:
                scores[k] += 0.20
            if kind == "HAS_TAIL" and re.search(
                r"after|beyond|later|thereafter", query, re.IGNORECASE
            ):
                scores[k] += 0.35
        if kind in kinds and years.intersection(periods):
            scores[k] += 0.24
        if kind in kinds and before.intersection(periods):
            scores[k] += 0.18
    return list(dict.fromkeys(seeds + order(scores)))


def select(ranked, docs, tokenizer, *, limit=MAX_ITEMS, cap=TOKEN_CAP):
    selected = {}
    remaining = cap
    for key in ranked:
        n = len(tokenizer.encode(f"[{key}] {docs[key]}\n").ids)
        if n <= remaining:
            selected[key] = docs[key]
            remaining -= n
        if len(selected) == limit:
            break
    return selected
