"""Top-three reader. Reference answers are loaded only after prediction."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ledgerlens import reader
from ledgerlens.data import Page, digest
from ledgerlens.graph import YEAR
from t2.corpus import HASHES, REV, ROOT, SIZES, corpus
from t2.number_match import metrics
from t2.pilot import tokens


def bundle(question, pages):
    if len(pages) != 3:
        raise ValueError("Three distinct pages required")
    page = Page(
        digest(json.dumps(list(pages))),
        json.dumps({"table": [[]], "passages": [p["context"] for p in pages.values()]}),
    )
    evidence = {k: v for k, v in page.evidence().items() if v}
    trace = {
        "page": page.name,
        "revision": page.key,
        "question": question,
        "evidence": evidence,
        "digests": {k: digest(v) for k, v in evidence.items()},
        "paths": {f"text_{i}": [key] for i, key in enumerate(pages)},
        "retrieval_ms": 0,
    }
    return page, trace


def candidates(text, terms):
    """Yield matching table rows with character offsets into the unmodified page."""
    years = {}
    for line in re.finditer(r"[^\n]+", text):
        cells = list(re.finditer(r"[^|]+", line.group()))
        if len(cells) < 2:
            continue
        if re.fullmatch(r"\s*\d*\s*", cells[0].group()):
            cells = cells[1:]
        if len(cells) < 2:
            continue
        header = {
            i: m.group() for i, c in enumerate(cells) if (m := YEAR.search(c.group()))
        }
        if len(header) >= 2:
            years = header
            continue
        label = set(tokens(cells[0].group()))
        overlap = terms & label
        if not overlap:
            continue
        amounts = []
        for i, c in enumerate(cells[1:], 1):
            m = reader.NUMBER.search(c.group())
            if m:
                amounts.append((years.get(i), line.start() + c.start() + m.start()))
        if amounts:
            yield len(overlap) / (len(label) + 1) ** 0.5, amounts


def rules(page, trace):
    q = trace["question"].lower()
    terms = set(tokens(q)) - {
        "the",
        "a",
        "for",
        "in",
        "by",
        "of",
        "what",
        "was",
        "and",
        "is",
        "to",
        "from",
        "on",
    }
    rows = [
        (score / (1 + 0.25 * i), key, values)
        for i, (key, text) in enumerate(trace["evidence"].items())
        for score, values in candidates(text, terms)
    ]
    if not rows:
        return {"prediction": None, "citations": [], "steps": []}
    _, key, amounts = max(rows, key=lambda r: r[0])
    _, refs = reader.numbered(trace["evidence"])
    positions = {span[0]: name for name, (src, span) in refs.items() if src == key}
    requested = set(YEAR.findall(q))
    amounts = [(y, positions[p]) for y, p in amounts if p in positions]
    if not amounts:
        return {"prediction": None, "citations": [], "steps": []}
    selected = [(y, v) for y, v in amounts if y in requested] or amounts
    selected.sort(key=lambda pair: pair[0] or "", reverse=True)
    first = selected[0][1]
    steps = [["multiply", first, "one"]]
    if len(amounts) > 1 and re.search(
        r"change|growth|increase|decline|decrease|difference", q
    ):
        second = (
            selected[-1][1]
            if len(selected) > 1
            else next(v for _, v in amounts if v != first)
        )
        steps = [["subtract", first, second]]
        if re.search(r"percent|growth|rate|%", q):
            steps.append(["divide", "#0", second])
    try:
        prediction, citations = reader.execute(steps, trace, page)
    except (ArithmeticError, ValueError):
        prediction, citations = None, []
    return {"prediction": prediction, "citations": citations, "steps": steps}


def references(subset):
    directory = ROOT if subset == "FinQA" else ROOT / subset
    for split, checksum in HASHES[subset].items():
        text = (directory / f"{split}.jsonl").read_text()
        if digest(text) != checksum:
            raise ValueError("Reference digest changed")
        yield (
            split,
            {
                row["id"]: row["program_answer"]
                for row in map(json.loads, text.splitlines())
            },
        )


def run(subset, mode, bedrock, workers=4):
    pool, queries = corpus(subset)
    expected = json.loads(Path("t2/retrieval-report.json").read_text())[subset][
        "bm25_graph"
    ]["sha256"]
    raw = (ROOT / f"{subset}-bm25_graph.json").read_text()
    if digest(raw) != expected:
        raise ValueError("Unverified retrieval archive")
    ranked = json.loads(raw)
    keys = list(queries)
    if mode == "dev":
        keys = sorted((k for k in keys if queries[k][2] == "dev"), key=digest)[:50]
    signature = digest(
        REV
        + mode
        + expected
        + Path(__file__).read_text()
        + Path(reader.__file__).read_text()
    )

    def predict(k):
        page, trace = bundle(queries[k][0], {i: pool[i] for i in ranked[k]})
        result = reader.answer(bedrock, trace, page) if bedrock else rules(page, trace)
        if bedrock and result["prediction"] is not None:
            result["steps"] = reader.parse_steps(result["raw"])
        return {
            field: result[field]
            for field in (
                "prediction",
                "citations",
                "steps",
                "input_tokens",
                "output_tokens",
                "total_ms",
            )
            if field in result
        }

    path = ROOT / f"{subset}-{mode}-answers.jsonl"
    records = {}
    if bedrock and path.exists():
        for row in map(json.loads, path.read_text().splitlines()):
            if (
                row["model"] != reader.MODEL
                or row.get("signature") != signature
                or row["id"] in records
            ):
                raise ValueError("Stale model archive")
            records[row["id"]] = row
    pending = [k for k in keys if k not in records]
    with (
        path.open("a" if bedrock else "w") as f,
        ThreadPoolExecutor(max_workers=workers) as pool_,
    ):
        for k, result in zip(pending, pool_.map(predict, pending), strict=True):
            row = {
                "id": k,
                "model": reader.MODEL if bedrock else "rules",
                "retrieval": expected,
                "signature": signature,
                **result,
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            records[k] = row
    if set(records) != set(keys):
        raise ValueError("Incomplete run")
    preds = {k: r["prediction"] for k, r in records.items()}
    report = {}
    gold = {}
    for split, refs in references(subset):
        if mode == "dev":
            refs = {k: v for k, v in refs.items() if k in preds}
        if refs:
            report[split] = metrics({k: preds[k] for k in refs}, refs)
            gold.update(refs)
    report["overall"] = metrics(preds, gold)
    if bedrock:
        report["usage"] = {
            field: sum(r[field] for r in records.values())
            for field in ("input_tokens", "output_tokens")
        }
    print(subset, report["overall"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--paid",
        choices=["dev", "full"],
        help="Bedrock: 100 dev or 23,088 full requests",
    )
    parser.add_argument("--workers", type=int, default=4, help="Concurrent requests")
    args = parser.parse_args()
    mode = args.paid or "rules"
    bedrock = reader.client(args.workers) if mode != "rules" else None
    report = {
        "revision": REV,
        "reader": reader.MODEL if bedrock else "rules",
        "mode": mode,
    }
    for subset in SIZES:
        if mode == "dev" and subset == "ConvFinQA":
            continue
        report[subset] = run(subset, mode, bedrock, args.workers)
    (ROOT / f"{mode}-nm.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
