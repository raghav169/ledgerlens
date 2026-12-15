# T2-RAGBench: financial page retrieval

On Amazon EC2, from the project root, use `make setup` and `make db` if
the local environment and HydraDB are not already running. Then run:

```sh
.venv/bin/python -m unittest t2.test_pilot
OPENBLAS_NUM_THREADS=2 .venv/bin/python -m t2.pilot
.venv/bin/python -m t2.full
.venv/bin/python -m t2.answers
```

## Number Match: rules-only control

The default run uses no LLM. It ranks table labels on the three retrieved
pages, then extracts a cell or computes change using the LedgerLens program
executor. This deliberately narrow heuristic cannot solve general questions.
It does not reuse predictions from the original FinQA experiment.

| Reader | FinQA | ConvFinQA | TAT-DQA | Weighted NM |
|---|---:|---:|---:|---:|
| Sonnet 5.5 + hybrid RRF (board) | 78.1% | 84.4% | 73.5% | 76.8% |
| GPT-5.4 + metadata BM25 (board) | 76.1% | 80.6% | 69.9% | 73.7% |
| LedgerLens rules only (local) | 4.90% | 25.25% | 23.55% | 17.12% |

[Board snapshot, 15 December 2026](https://t2ragbench.demo.hcds.uni-hamburg.de/) vs.
[local report](rules-nm.json). The board rows use different retrievers and
generators. This is not a model ablation or an official ranking.

3,952 of 23,088 matched; only 2,397 matched the signed numeric value
exactly. All 878 abstentions or invalid results count as misses. The
[public Number Match code](https://github.com/uhh-hcds/encourage/blob/31fdb065d9122a32046866ee531e712c15b8ab13/src/encourage/metrics/number_match.py)
compares magnitudes after power-of-ten normalization with a strict 1%
tolerance and a near-zero threshold of 0.01. We checked its per-item
decisions against the local scorer for every prediction using `program_answer`.
The organizers' deployed revision is unconfirmed.

The optional `--paid dev` flag sends the first 50 SHA-256-ordered dev IDs
per FinQA and TAT-DQA (100 calls total) through the existing Bedrock Opus
reader using question text and three retrieved pages. `--paid full` requests
23,088 calls. Both incur charges and write local checkpoints. Neither run is
part of the published results. Review costs and data permissions before use.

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
Match. Dataset credit: [T2-RAGBench authors](https://aclanthology.org/2026.eacl-long.8/),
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
The retrieval pilot did not generate answers. No
[submission](https://t2ragbench.demo.hcds.uni-hamburg.de/submission.html) was made.
