import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from ledgerlens.data import LOCAL, MODEL, artifact, digest, encode

ROOT = LOCAL / "t2"
REV = "adf7fe1541ac37351ce1142544d8e3b43010ed92"
BASE = f"https://huggingface.co/datasets/G4KMU/t2-ragbench/resolve/{REV}/data"
SIZES = {"FinQA": (2789, 8281), "ConvFinQA": (1806, 3458), "TAT-DQA": (2723, 11349)}
HASHES = {
    "FinQA": {
        "dev": "24048e3250d4178c7fb433aea21439dca23f62abbcbd00d415d9798902a544a5",
        "test": "c2a7e3e35369836b64d1c521520189317e63b4ccf63c2e176736aff28a7aa95f",
        "train": "5fcaf279e4e9cc93708e7f775d06f3f20d1bc142d2bb5b98545846eb84ede4e8",
    },
    "ConvFinQA": {
        "all": "31dc9aa01a24eb27d082445c08c976580239311a305be6542b23059763cd9206"
    },
    "TAT-DQA": {
        "dev": "ee53ad7b17a423be629394f23f60875c376c7343ed3660cd7ebf7483bdfb0f0b",
        "test": "eb5e253778c8505b61b0718b1b474fadbf06edb150f98771d75ab688278e115b",
        "train": "2ea02e3a7ae0961abe02fbeaad7344e611ac2ca312b1d4e9ff45a3e37814b167",
    },
}


def query_text(row):
    return row["question"]


def document(row):
    page = {k: row[k] for k in ("company_name", "report_year", "context")}
    page["company_symbol"] = row.get("company_symbol", "")
    # TAT-DQA markdown omits the numeric index column present in FinQA.
    page["table"] = row.get("table")
    if page["table"] is None:
        page["table"] = "\n".join(
            "| " + line.strip()
            for line in page["context"].splitlines()
            if line.strip().startswith("|")
        )
    return page


def corpus(subset):
    if Path("/sys/class/dmi/id/sys_vendor").read_text().strip() != "Amazon EC2":
        raise RuntimeError("EC2 only")
    ROOT.mkdir(parents=True, exist_ok=True)
    pages, queries = {}, {}
    directory = ROOT if subset == "FinQA" else ROOT / subset
    directory.mkdir(exist_ok=True)
    for split, expected in HASHES[subset].items():
        path = directory / f"{split}.jsonl"
        suffix = "turn_0.jsonl" if split == "all" else f"{split}/metadata.jsonl"
        if not path.exists():
            with urllib.request.urlopen(f"{BASE}/{subset}/{suffix}", timeout=90) as f:
                raw = f.read()
        else:
            raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected {split} digest")
        if not path.exists():
            path.write_bytes(raw)
        for line in raw.splitlines():
            row = json.loads(line)
            key = row["context_id"]
            page = document(row)
            if pages.setdefault(key, page) != page:
                raise ValueError("Conflicting page metadata")
            if row["id"] in queries or row["split"] != split:
                raise ValueError("Invalid ID or split")
            queries[row["id"]] = (query_text(row), key, split)
    if (len(pages), len(queries)) != SIZES[subset]:
        raise ValueError(f"Incomplete {subset} pool")
    # Context IDs encode splits. Do not give dev pages priority in tied rankings.
    return dict(sorted(pages.items(), key=lambda item: digest(item[0]))), queries


def load():
    pool, queries = corpus("FinQA")
    return pool, {i: (q, k) for i, (q, k, s) in queries.items() if s == "dev"}


def header(page):
    return f"{page['company_name']} {page['company_symbol']} {page['report_year']}"


def dense(pages, questions):
    texts = [header(p) + "\n" + p["table"] + "\n" + p["context"] for p in pages]
    texts.extend(questions)
    path = ROOT / (digest(json.dumps([MODEL, "mean256", texts])) + ".npy")
    if not path.exists():
        tokenizer = Tokenizer.from_file(str(artifact(MODEL, "tokenizer.json")))
        np.save(path, encode(texts, tokenizer))
    vectors = np.load(path, allow_pickle=False)
    if vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all():
        raise ValueError("Invalid vector cache")
    return vectors[len(pages) :] @ vectors[: len(pages)].T


if __name__ == "__main__":
    pool, queries = load()
    print(dense(list(pool.values()), [q for q, _ in queries.values()]).shape)
