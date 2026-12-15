# LedgerLens: graph RAG for financial question answering

LedgerLens answers numerical questions about a financial report excerpt. It uses
[SelfGraph](https://github.com/hydra-db/selfgraph) and [HydraDB](https://github.com/hydra-db/hydradb)
to find related rows, then shows the source of each amount and the arithmetic
behind the answer.

[Reproduce the results](#quickstart) · [Benchmark protocol](docs/benchmark.md) ·
[Reader experiments](docs/consensus.md) · [Runbook](docs/release.md) · [Cite LedgerLens](CITATION.cff)

![Illustrative debt schedule: the graph connects 30 due thereafter to 120 total debt. Dividing the two gives 25%.](assets/evidence.svg)

**Cross-document retrieval:** On [T2-RAGBench](t2/README.md), LedgerLens
found the target page in the top three for **20,839 of 23,088 questions**
(90.26% recall@3; 79.43% MRR@3). These local retrieval metrics include
FinQA development queries. A separate rules-only reader scored
**17.12% Number Match**; the Opus reader has not been evaluated on T2.
[Interactive benchmark showcase](t2/showcase.html) (open the downloaded HTML in a browser).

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

## Scope and ranking

**Is LedgerLens ranked on FinQA?** No. As of 15 December 2026, the
[public CodaLab board](https://codalab.lisn.upsaclay.fr/competitions/1846/results/2858)
showed 75.43% as its highest execution score. LedgerLens was evaluated on EC2,
not submitted. Historical splits and scoring protocols differ. A higher local
percentage does not establish a world ranking. [Comparison notes](docs/consensus.md#what-the-leaderboard-measures)

**Can I ask about any filing?** No. The viewer replays recorded questions
over supplied FinQA excerpts. It is not a hosted chat service, PDF importer or
cross-filing search engine. Source checks prove which values were used, not
whether the model chose the right accounting interpretation.

**Where are the data and model outputs?** The repository contains compact
execution traces and aggregate results. Raw filings, model prose, credentials
and generated HTML stay outside Git. See the [FinQA dataset and terms](https://github.com/czyssrs/FinQA)
and [reproduction runbook](docs/release.md).
