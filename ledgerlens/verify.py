import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from .data import LOCAL, MODEL, artifact, digest, load
from .retrieval import MAX_ITEMS, SYSTEMS, TOKEN_CAP


def paired(pages, system):
    # Resample whole excerpts, not correlated questions on the same page.
    totals = np.array([[sum(d), len(d)] for d in pages.values()])
    rng = np.random.default_rng(42)
    samples = rng.integers(len(totals), size=(5000, len(totals)))
    deltas, sizes = totals[samples].sum(axis=1).T
    bounds = np.percentile(100 * deltas / sizes, [2.5, 97.5])
    print(
        f"graph minus {system}: {100 * totals[:, 0].sum() / totals[:, 1].sum():.2f} pp "
        f"(dev bootstrap {bounds[0]:.2f}, {bounds[1]:.2f})"
    )


def main():
    queries, labels = load("dev")
    pages = {qid: (page, q) for qid, page, q in queries}
    tokenizer = Tokenizer.from_file(str(artifact(MODEL, "tokenizer.json")))
    hits = {}
    with (LOCAL / "dev-883-retrieval.jsonl").open() as stream:
        for line in stream:
            trace = json.loads(line)
            qid, system = trace["qid"], trace["system"]
            page, question = pages[qid]
            key = (qid, system)
            if key in hits or system not in SYSTEMS or trace["question"] != question:
                raise ValueError(f"Invalid trace {key}")
            docs, selected = page.evidence(), trace["evidence"]
            if trace["revision"] != page.key or not 0 < len(selected) <= MAX_ITEMS:
                raise ValueError(f"Wrong snapshot or selection size: {key}")
            tokens = 0
            for k, text in selected.items():
                if docs[k] != text or digest(text) != trace["digests"][k]:
                    raise ValueError(f"Changed evidence {key} {k}")
                path = trace["paths"][k]
                if path[0] != page.name or path[-1] != k:
                    raise ValueError(f"Unlinked source {key} {k}")
                if (
                    system == "graph"
                    and k.startswith("table_")
                    and path[1] != "CONTAINS_SCHEDULE"
                ):
                    raise ValueError(f"Missing schedule traversal {key} {k}")
                tokens += len(tokenizer.encode(f"[{k}] {text}\n").ids)
            if tokens > TOKEN_CAP:
                raise ValueError(f"Context overflow: {key}")
            hits[key] = int(labels[qid][0].issubset(selected))
    expected = json.loads(Path("docs/dev-recall.json").read_text())
    for system in SYSTEMS:
        count = sum(hits[qid, system] for qid in pages)
        if expected[system] != count:
            raise ValueError(f"{system}: expected {expected[system]}, measured {count}")
        print(f"{system}: {count}/{len(pages)}")
        if system != "graph":
            groups = defaultdict(list)
            for qid, (page, _) in pages.items():
                groups[page.key].append(hits[qid, "graph"] - hits[qid, system])
            paired(groups, system)


if __name__ == "__main__":
    main()
