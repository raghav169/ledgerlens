# T2-RAGBench: financial page retrieval

On Amazon EC2, from the project root, use `make setup` and `make db` if
the local environment and HydraDB are not already running. Then run:

```sh
.venv/bin/python -m unittest t2.test_pilot
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m t2.pilot
.venv/bin/python -m t2.full
```

## All-split retrieval

The full run checks the three frozen FinQA dev rankings against the pilot,
so run the pilot first. Each subset has its own candidate pool and HydraDB
namespace. Each query uses only its question text. `full-report.json` under
`.local/t2/` records source and archive checksums, exact rank counts and
split metrics. Ranked archives are ordered lists of three distinct IDs,
not organizer-approved upload files.

| Pool | Pages | Queries | BM25 MRR@3 | + metadata | + graph features | Final recall@3 |
|---|---:|---:|---:|---:|---:|---:|
| FinQA | 2,789 | 8,281 | 80.64% | 86.61% | 87.71% | 95.64% |
| ConvFinQA | 1,806 | 3,458 | 80.54% | 86.19% | 86.75% | 94.71% |
| TAT-DQA | 2,723 | 11,349 | 68.42% | 70.79% | 71.15% | 84.98% |
| Query-weighted | 7,318 | 23,088 | 74.62% | 78.77% | 79.43% | 90.26% |

The last two boosts are cumulative. FinQA dev was used for selection and
is included above. Separate test MRR@3 was 86.92% on FinQA (1,147) and
69.65% on TAT-DQA (1,144). TAT-DQA has a duplicate page text across train
and test affecting four test questions; score by exact ID, not text.
Its tables are extracted from markdown and company names replace missing
tickers for grouping. ConvFinQA has one split, shares source pages with
FinQA, and was not used for tuning. No all-split tuning was performed.

These are local retrieval metrics, not the leaderboard's weighted Number
Match. No generation or upload. Dataset credit: [T2-RAGBench authors](https://aclanthology.org/2026.eacl-long.8/),
[G4KMU/t2-ragbench](https://huggingface.co/datasets/G4KMU/t2-ragbench) (CC BY 4.0).

## FinQA pilot

The [pinned release](https://huggingface.co/datasets/G4KMU/t2-ragbench/tree/adf7fe1541ac37351ce1142544d8e3b43010ed92)
supplies all 2,789 FinQA pages but only 883 dev queries. The ranker gets
question text, not query metadata, answers or target IDs. Ties use ascending
SHA-256 of page ID. A miss scores zero; a hit at rank r scores 1/r for MRR@3.
All downloads, ranked IDs, vectors and `dev-report.json` stay in `.local/t2/`.
SelfGraph uses a separate `t2_finqa_v1` namespace in the local HydraDB.

| Development method | First | Top three | MRR@3 (%) |
|---|---:|---:|---:|
| Quantized MiniLM, table first, 256 tokens | 243 | 438 | 37.20 |
| BM25 | 625 | 816 | 80.52 |
| Equal reciprocal rank fusion | 425 | 622 | 58.32 |
| Fusion + metadata boost | 554 | 706 | 70.52 |
| Fusion + metadata boost + graph features | 568 | 729 | 72.61 |
| BM25 + graph features | 635 | 830 | 81.84 |
| BM25 + metadata boost | 705 | 845 | 86.96 |
| BM25 + metadata boost + graph features | 712 | 851 | 87.81 |

Both base representations include issuer and report year. The extra metadata
boost rewards explicit company/ticker and report year matches. Graph features
use row-label BM25 and year overlap from the first four table lines, read
from issuer-to-page edges. These are heuristics, not multi-hop reasoning or
evidence that a graph engine outperforms the same features stored flat.
The BM25 variants with boosts were added after the first dev comparison.
Against boosted BM25, graph features recovered 11 top-three hits and lost 5.

This is development selection, not a held-out result. The leaderboard's
FinQA pool includes this dev split. Disclose that overlap for any full run.
No answers were generated, no Number Match was measured, and no
[submission](https://t2ragbench.demo.hcds.uni-hamburg.de/submission.html) was made.
