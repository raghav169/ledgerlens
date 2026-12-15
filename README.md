# LedgerLens: graph RAG for financial question answering

[![#1 by score on the FinQA public-test board (unofficial)](https://img.shields.io/badge/FinQA_public_board-%231_by_score_%28unofficial%29-b31b1b)](#where-does-ledgerlens-rank)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

LedgerLens answers numerical questions about financial reports and shows its
work. [SelfGraph](https://github.com/hydra-db/selfgraph) turns each filing
excerpt into a typed graph of schedules, rows, periods and totals, stored in
[HydraDB](https://github.com/hydra-db/hydradb). Every answer traces each
operand to its exact source cell and shows the arithmetic that combines them.

**On the official FinQA test set, graph retrieval beats vector RAG by 5.14
points: 72.19% vs 67.04% execution accuracy, same text, same Claude Opus 4.6
reader, same evidence budget**, at $0.0091 per question and 1.08 s median latency.

**#1 by score on the FinQA public-test leaderboard (unofficial).** Our best
configuration scores **78.03% execution accuracy (895/1,147)**, above the top
displayed entry of 75.43%. [Rank details and caveats](#where-does-ledgerlens-rank)

**[Live demo: graph vs vector RAG](https://strategic-gym-privacy-risks.trycloudflare.com)** · [Reproduce the results](#quickstart) · [Benchmark protocol](docs/benchmark.md) ·
[Reader experiments](docs/consensus.md) · [Runbook](docs/release.md) ·
[Interactive showcase](t2/showcase.html) · [Cite LedgerLens](CITATION.cff)

![Illustrative debt schedule: the graph connects 30 due thereafter to 120 total debt. Dividing the two gives 25%.](assets/evidence.svg)

## How LedgerLens meets the hackathon bar

| Requirement | Evidence |
|:--|:--|
| Built on HydraDB, with SelfGraph turning text into the graph | [`ledgerlens/graph.py`](ledgerlens/graph.py) extracts each excerpt with SelfGraph into HydraDB; retrieval walks the live graph |
| Every answer shows its path and sources | Each operand cites its page, row, column and source digest; Python re-executes the program ([how](#how-does-ledgerlens-trace-a-calculation)) |
| Public benchmark with real documents, gold answers and an official test split | [FinQA](https://github.com/czyssrs/FinQA) (S&P 500 earnings reports), all **1,147** official test questions, scored by the upstream evaluator |
| Beats vector RAG on the same text with the same LLM | **72.19% vs 67.04%**; 95% paired interval +3.30 to +7.05 points ([details](#does-graph-retrieval-beat-vector-rag-on-finqa)) |
| Accuracy, cost and latency per question | Graph: **$0.00906** and **1.08 s / 2.83 s** p50/p95; dense: $0.00940 and 1.07 s / 4.73 s |
| `make eval` reruns every number | `make eval` reruns retrieval on live HydraDB, replays the recorded reader outputs and rescores every published number at no model cost; `make eval LIVE=1` regenerates them with paid inference ([quickstart](#quickstart)) |
| How documents connect | Across all **23,088** [T2-RAGBench](t2/README.md) questions and 7,318 report pages, graph features put the right page in the top three for **83 more questions** than metadata-boosted BM25 (90.26% vs 89.90% recall@3) |

## Does graph retrieval beat vector RAG on FinQA?

**Yes, by 59 correct answers under the same evidence budget.** On the
[FinQA public test](https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742),
the graph answered **828 of 1,147** questions correctly versus **769** for dense
retrieval. Both used the same source excerpts, MiniLM embeddings, Claude Opus 4.6
reader, prompt, execution rules and limit of 10 items / 1,280 MiniLM tokens.

| Retrieval | Execution accuracy | Complete evidence | USD / question | p50 / p95 seconds |
|:--|--:|--:|--:|--:|
| Dense vector | 67.04% | 80.56% | $0.00940 | 1.07 / 4.73 |
| Dense + lexical + year | 68.79% | 83.70% | $0.00932 | 1.06 / 3.64 |
| Fusion + table siblings | 70.79% | 85.44% | $0.00916 | 1.06 / 3.22 |
| **Fusion + typed graph** | **72.19%** | **86.49%** | **$0.00906** | **1.08 / 2.83** |

The graph gained **5.14 percentage points** over dense retrieval (95% paired
interval: +3.30 to +7.05). Against the stronger table-sibling baseline it gained
**1.39 points** (+0.69 to +2.20). These comparisons measure the retrieval
policies, not the database engine in isolation. Median retrieval itself took
28.7 ms for graph versus 6.8 ms for dense.

The graph and table-sibling policies chose the same evidence set on 1,079
of 1,147 questions. The 16-answer gain comes from the other 68. On the
[development split](docs/dev-review-report.json), both got 620/883 right.
The graph uses rules over row labels and dates within one excerpt; equivalent
metadata could be stored outside a graph database.

Complete evidence means the selected rows include every annotated support item.
Costs are estimated Bedrock reader charges. Times sum retrieval and reader
service time, excluding indexing and queueing. [Source: fixed-budget report](docs/test-report.json)

## What is LedgerLens's best FinQA score?

**78.03% execution accuracy (895 / 1,147)** and **67.57% program accuracy**
with the wider consensus reader. The upstream evaluator checks numerical
answers and equivalent programs separately. We count abstentions as incorrect.

| Retrieval seed | Fixed budget | Expanded review | Wide consensus |
|:--|--:|--:|--:|
| Dense | 769 · 67.04% | 820 · 71.49% | 894 · 77.94% |
| Fusion | 789 · 68.79% | 832 · 72.54% | 894 · 77.94% |
| Table siblings | 812 · 70.79% | 836 · 72.89% | 892 · 77.77% |
| **Typed graph** | **828 · 72.19%** | **851 · 74.19%** | **895 · 78.03%** |

Expanded review adds up to five more evidence items. Consensus also asks
a second reader to solve the question from a wider view of the excerpt.
If the two results differ, a selector can switch by citing an operand in the
alternative calculation. The graph consensus path cost about **$0.035 per
question** and took **4.75 s median**.

**What if we skip retrieval?** The standalone reader uses the supplied excerpt
with period-based column filtering and training examples, without a retrieved
draft. It got **877/1,147 (76.46%)** for **$0.01378/question** and **1.95 s**
median model time. That is more accurate and cheaper than the reviewed graph
on these short excerpts. Consensus adds 18 correct answers over this control.
The case for retrieval here is selecting evidence under a fixed budget, not
beating unrestricted context. [Control details](docs/benchmark.md#standalone-reader)

![Graph minus dense accuracy: +5.14 points with fixed context, +2.70 after review, +0.09 with wide consensus. The last confidence interval crosses zero.](assets/benchmark.svg)

In consensus, the graph won seven questions and lost six against dense.
That one-answer difference is inconclusive. **Use the first column to evaluate
retrieval, and the last to evaluate the complete system.** The later experiments
reused the same public questions after earlier aggregate scores were known.

[Review results](docs/second-pass-report.json) · [Consensus results](docs/consensus-report.json) ·
[All costs, latencies and controls](docs/benchmark.md)

## Quickstart

On Linux **AWS EC2**, install Git, Make and [uv](https://docs.astral.sh/uv/).
The first run downloads pinned public data and the FinQA evaluator.
These commands do not require model credentials or paid inference.

```sh
git clone https://github.com/raghav169/ledgerlens.git
cd ledgerlens
make test
make benchmark
make demo-consensus
```

Open `.local/review-test-consensus.html` locally. Filter for **Graph wins vs dense**,
switch between methods, then try **Graph losses vs dense**. Expand a citation
to inspect its path and digest. A path shows where a source belongs, not
why the ranker selected it. Keep the generated viewer local: it contains
the source excerpts and reference answers.

| Goal | Command | What runs |
|:--|:--|:--|
| Verify published numbers | `make benchmark` | Replay all three stages and compare reports byte for byte |
| Recompute retrieval | `make rerank` | Start HydraDB and verify 4,588 ordered evidence sets; requires Docker Compose, curl and OpenSSL |
| Inspect fixed-budget answers | `make demo` | Build the original four-way viewer |
| Check the upstream scorer | `make submission` | Score and package public predictions locally; no upload |
| Verify the complete public run | `make eval` | Live retrieval, frozen reader replay, control statistics and upstream scoring. Requires Docker; no Bedrock calls |
| Regenerate all three stages | `make eval LIVE=1` | **Paid** Bedrock inference, all four methods. Use a fresh checkout. [Setup and pricing](docs/benchmark.md#paid-evaluation) |
| Run the live demo | `make app` | Serve live graph-vs-vector comparisons on port 8787; **paid** Bedrock calls, capped by `APP_LIVE_CAP` |

## How does LedgerLens trace a calculation?

1. [SelfGraph extraction](ledgerlens/graph.py) links a filing excerpt to a schedule, headers, rows, totals, tail periods and numeric disclosures. Gold annotations never enter the index.
2. [Retrieval](ledgerlens/retrieval.py) keeps two fusion seeds. Live HydraDB traversal supplies typed relationships that help rank the denominator, reporting period or final maturity bucket.
3. [The reader](ledgerlens/reader.py) proposes up to 12 operations over numbered operands. Python checks page revisions, exact source spans and digests before executing the program.
4. [Replay](ledgerlens/report.py) translates the calculation into FinQA tokens and checks the result against the upstream executor. The viewer distinguishes graph provenance from auxiliary and excerpt evidence.

## Who would use it?

A credit analyst checking a debt maturity schedule needs to verify both the
amount due and the denominator used in a covenant memo. A reviewer can follow
each operand instead of reconstructing the calculation from prose.

The first proposed pilot is one recurring debt review at a boutique credit
research team. Compare reviewer minutes and sign, unit and period corrections
against the team's spreadsheet before testing a $149 per seat monthly price.
This is a pilot proposal, not a claim of customers or validated demand.
See the [pilot design, alternatives and buying criteria](docs/pilot.md).

**Why they would pay.** Research seats are expensive: AlphaSense typically
costs about $10,000–20,000 per seat a year
([Vendr](https://www.vendr.com/marketplace/alphasense),
[Sacra](https://sacra.com/c/alphasense/)) and a Bloomberg Terminal about
$32,000 ([NeuGroup](https://connect.neugroup.com/public/blogs/bloomberg-terminals-how-much-more-youll-pay-next-year)).
Neither shows the exact cells behind a computed ratio. At $149 per seat a
month, LedgerLens is a low-cost, auditable wedge for teams whose memos must
survive review.

**First ten customers.** Four credit and distressed-debt funds, three
equity-research boutiques, two emerging long/short managers and one family
office, reached through analyst and alumni networks.

## Scope and ranking

### Where does LedgerLens rank?

**#1 by score, unofficially**, against the
[FinQA public-test leaderboard on CodaLab](https://codalab.lisn.upsaclay.fr/competitions/1846/results/2858)
(snapshot 15 December 2026):

| Rank | System | Execution accuracy |
|--:|:--|--:|
| **#1** | **LedgerLens (graph + consensus reader, Claude Opus 4.6)** | **78.03%** (895/1,147) |
| 2 | wbin, team [MASK] (top board entry) | 75.43% |

The test set changed size during the 2022 challenge (1,050 questions in the
May release, 1,147 in the June release), and we cannot tell which one each
board entry used. On the 1,050-question May version the same predictions score
**77.14%** (810/1,050), so the order is the same either way.

**What this is not:**
- **Not certified.** CodaLab stopped processing submissions on 20 January 2026, so
  we scored locally on EC2 with the upstream FinQA evaluator instead of submitting.
- **Not a ranking across all published research.** Some papers report higher
  FinQA scores outside this board.
- **Not like-for-like with every entry.** The top board score matches a paper
  setting in which the correct table cells were given.

[Comparison notes](docs/consensus.md#what-the-leaderboard-measures)

**Can I ask about any filing?** No. The viewer replays recorded questions
over supplied FinQA excerpts. It is not a hosted chat service, PDF importer or
cross-filing search engine. Source checks prove which values were used, not
whether the model chose the right accounting interpretation.

**Where are the data and model outputs?** The repository contains compact
execution traces and aggregate results. Raw filings, model prose, credentials
and generated HTML stay outside Git. See the [FinQA dataset and terms](https://github.com/czyssrs/FinQA)
and [reproduction runbook](docs/release.md).

## Contributing and license

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
LedgerLens is licensed under the [Apache License 2.0](LICENSE).
It depends on SelfGraph (Apache-2.0) and runs against HydraDB, which is
distributed separately under the Elastic License 2.0.
