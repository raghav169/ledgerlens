"""Recompute comparison diagnostics from the four frozen retrieval arms."""

import json
import statistics
from collections import defaultdict
from pathlib import Path

from .consensus_test_run import RECORDS
from .data import load
from .report import ARCHIVE
from .review_metrics import cost
from .run import LIVE_SYSTEMS


def main():
    if Path("/sys/class/dmi/id/sys_vendor").read_text().strip() != "Amazon EC2":
        raise RuntimeError("Run only on EC2")
    _, labels = load("test")
    sets = defaultdict(dict)
    calls = {}
    correct = disclosures = items = 0
    with ARCHIVE.open() as traces, RECORDS.open() as decisions:
        for row, decision in zip(
            map(json.loads, traces), map(json.loads, decisions), strict=True
        ):
            qid, system = row["qid"], row["system"]
            if (qid, system) != (decision["qid"], decision["system"]) or system in sets[
                qid
            ]:
                raise ValueError("Unmatched or duplicate trace")
            sets[qid][system] = set(row["keys"])
            if system == "graph":
                calls[qid] = decision["calls"][0]
                correct += decision["candidate"] == labels[qid][1]
                items += len(row["keys"])
                disclosures += sum(
                    "HAS_DISCLOSURE" in path for path in row["paths"].values()
                )
    if sets.keys() != labels.keys() or any(
        set(group) != set(LIVE_SYSTEMS) for group in sets.values()
    ):
        raise ValueError("Incomplete control")
    print(
        json.dumps(
            {
                "n": len(labels),
                "independent_correct": correct,
                "independent_usd_per_question": statistics.mean(
                    cost(c["usage"]) for c in calls.values()
                ),
                "independent_median_ms": statistics.median(
                    c["ms"] for c in calls.values()
                ),
                "identical_graph_sibling_sets": sum(
                    g["graph"] == g["siblings"] for g in sets.values()
                ),
                "graph_items": items,
                "disclosure_paths": disclosures,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
