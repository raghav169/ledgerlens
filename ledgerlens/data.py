import hashlib
import json
import urllib.request
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

LOCAL = Path(".local")
FINQA = "https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/"
MODEL = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9/"
HASHES = {
    "train.json": "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6",
    "dev.json": "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51",
    "test.json": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
    "onnx/model_quantized.onnx": "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def artifact(base, name):
    LOCAL.mkdir(exist_ok=True)
    path = LOCAL / Path(name).name
    if path.exists():
        raw = path.read_bytes()
    else:
        with urllib.request.urlopen(base + name, timeout=90) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected digest: {path}")
    if not path.exists():
        path.write_bytes(raw)
    return path


@dataclass(frozen=True)
class Page:
    name: str
    text: str

    @property
    def key(self):
        return digest(self.name + "\n" + self.text)[:24]

    def evidence(self):
        data = json.loads(self.text)
        items = {f"text_{i}": s for i, s in enumerate(data["passages"]) if s.strip()}
        header, *rows = data["table"]
        items["table_0"] = " | ".join(header)
        for i, row in enumerate(rows, 1):
            items[f"table_{i}"] = " | ".join(
                f"{header[j]}: {v}" if j < len(header) else v for j, v in enumerate(row)
            )
        return items


def snapshot(record):
    # FinQA bundles predicted retrieval and gold annotations alongside raw text.
    body = {
        "passages": record["pre_text"] + record["post_text"],
        "table": record["table"],
    }
    return Page(record["id"].rsplit("-", 1)[0], json.dumps(body, ensure_ascii=False))


def load(split):
    records = json.loads(artifact(FINQA, split + ".json").read_bytes())
    queries, labels = [], {}
    for record in records:
        qid, qa = record["id"], record["qa"]
        queries.append((qid, snapshot(record), qa["question"]))
        labels[qid] = (set(qa["gold_inds"]), qa["exe_ans"])
    if len(queries) != len(labels):
        raise ValueError("Duplicate question ID")
    return queries, labels


@cache
def encoder():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(artifact(MODEL, "onnx/model_quantized.onnx")), opts)


def encode(texts, tokenizer):
    model = encoder()
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=256)
    batches = []
    for i in range(0, len(texts), 64):
        batch = tokenizer.encode_batch(texts[i : i + 64])
        ids = np.array([v.ids for v in batch])
        mask = np.array([v.attention_mask for v in batch])
        hidden = model.run(
            None,
            {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            },
        )[0]
        vectors = (hidden * mask[:, :, None]).sum(axis=1)
        batches.append(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return np.concatenate(batches).astype("float32")


def index(queries, *, include_queries=True):
    tokenizer = Tokenizer.from_file(str(artifact(MODEL, "tokenizer.json")))
    texts = {q for _, _, q in queries} if include_queries else set()
    for _, page, _ in queries:
        texts.update(page.evidence().values())
    ordered = sorted(texts, key=lambda s: (len(s), s))
    key = digest(json.dumps([MODEL, ordered]))
    path = LOCAL / f"{key}.npy"
    if not path.exists():
        np.save(path, encode(ordered, tokenizer))
    vectors = np.load(path, allow_pickle=False)
    if vectors.shape != (len(ordered), 384) or not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding index")
    return dict(zip(ordered, vectors)), tokenizer
