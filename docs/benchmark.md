# FinQA benchmark protocol and results

[LedgerLens](../README.md) / [Runbook](release.md) / [Consensus experiment](consensus.md)

Financial evidence retrieval for analysts reviewing a supplied report excerpt.
SelfGraph extracts schedules, totals, tail periods and numeric disclosures from
FinQA source text. HydraDB serves the filing and schedule traversals at query
time. The shared reader proposes arithmetic; Python checks its operands against
the selected source revision and executes a bounded list of operations.

## Try the submission

On a Linux EC2 instance with `uv` and Make, from the repository root:

```sh
make test
make benchmark        # replay all four methods at all three stages; no Bedrock
make demo-consensus   # open .local/review-test-consensus.html locally
```

The first replay downloads pinned data and scoring code. No AWS model access
or live database is needed for replay. For a fresh retrieval run, install Docker
Compose v2, curl and OpenSSL and run `make rerank`. This starts HydraDB and
checks the ordered evidence hashes of all 4,588 retrievals against the archive.
See [operations and submission](release.md).

## FinQA public test: 895 / 1,147

Strict execution accuracy on the same 1,147 questions for every column:

| Retrieval seed | Original | Expanded review | Consensus | Consensus correct |
|---|---:|---:|---:|---:|
| Dense | 67.04% | 71.49% | 77.94% | 894 |
| Fusion | 68.79% | 72.54% | 77.94% | 894 |
| Table siblings | 70.79% | 72.89% | 77.77% | 892 |
| SelfGraph + HydraDB | **72.19%** | **74.19%** | **78.03%** | **895** |

**Where the graph helps:** with the original fixed evidence budget the graph
beat dense retrieval by 59 answers and table siblings by 16. The consensus
reader adds a shared, wider view of the excerpt, executes a second program,
and adjudicates disagreements. Its graph seed beat dense by just one answer
(95% paired excerpt interval: -0.53 to +0.72 percentage points). The higher
score is a system result, not evidence of a larger graph effect.

The graph consensus run had 11 invalid or abstained answers, counted as wrong.
Estimated unshared reader cost was $0.035 per question. Median and p95 summed
service times were 4.75 s and 16.01 s. These are archived measurements, not
latencies of the offline viewer. Upstream program accuracy was 67.57%.
All results are locally evaluated, not an official ranking. Training exposure
of the foundation model to public benchmark data is unknown.

[Consensus report](consensus-report.json) · [Method and controls](consensus.md) ·
[Original report](test-report.json) · [Reviewed report](second-pass-report.json)

### Standalone reader

Giving the alternative solver the supplied excerpt without any retrieval seed
produced 877/1,147 correct (76.46%). It still projects table periods and uses
training-only hints. It beats the expanded graph review (851) at lower model
cost ($0.01378 vs $0.01847 per question). Its median call was 1,954.54 ms;
that excludes prompt preparation and differs from the summed times below.
Consensus adds 18 answers (32 wins, 14 losses; +1.57 points, 95% paired
excerpt interval +0.43 to +2.77). No full-filing search was evaluated.

The graph reader and sibling baseline tied at 620/883 development answers.
On public test they selected identical sets on 1,079 questions. The typed graph
is a rule-based policy on schedule membership, labels and dates. A path records
provenance, not a causal explanation: 4,690 of 11,420 graph-selected items
have a `HAS_DISCLOSURE` path, which gets no graph-specific score boost.
The dense baseline uses quantized MiniLM-L6; stronger encoders were not tested.

Run `make controls` for the aggregate calculations. The solver is shared across
seeds, so only the first call per graph record is charged for this control.

### What does each configuration cost?

USD per question and p50 / p95 seconds of summed service time from the original
EC2 runs. Each column charges the full path, without cross-method cache discounts.
These are not fresh replay timings or the latency of a hosted API.

| Retrieval seed | Fixed USD | p50 / p95 | Review USD | p50 / p95 | Consensus USD | p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.00940 | 1.07 / 4.73 | 0.01919 | 2.96 / 9.23 | 0.03640 | 5.08 / 17.90 |
| Fusion | 0.00932 | 1.06 / 3.64 | 0.01905 | 2.84 / 9.07 | 0.03596 | 4.99 / 17.15 |
| Table siblings | 0.00916 | 1.06 / 3.22 | 0.01867 | 2.45 / 8.41 | 0.03541 | 4.81 / 16.54 |
| Typed graph | 0.00906 | 1.08 / 2.83 | 0.01847 | 2.33 / 8.20 | 0.03498 | 4.75 / 16.01 |

## Public FinQA: reviewed answers

The second pass answered **851/1,147 (74.19%)** correctly. It corrected
31 first-pass errors and introduced eight. The net gain was 2.01 percentage
points (95% paired excerpt bootstrap: 0.81 to 3.31). This follow-up experiment
used the same public questions after the original aggregate score was known.
It is not a new holdout or an official submission.

| Same review policy | Correct | Execution | Complete evidence | Reader USD/question |
|---|---:|---:|---:|---:|
| Dense seed | 820 | 71.49% | 88.32% | 0.01919 |
| Fusion seed | 832 | 72.54% | 88.40% | 0.01905 |
| Table siblings | 836 | 72.89% | 89.28% | 0.01867 |
| Typed graph | 851 | 74.19% | 90.41% | 0.01847 |

Every method keeps its original evidence and adds up to five items (640
MiniLM tokens) using lexical scores and adjacency, so the reviewed dense
seed is **not** a vector-only system. An Opus 4.6 reviewer may keep, replace
or abstain. A malformed review retains the original result (26 graph cases).
New operands must reference supplied IDs. We rebind them by source and span
before replay. The graph leads reviewed dense by 2.70 points (1.24 to 4.29)
and reviewed siblings by 1.31 points (0.61 to 2.14).

On development data, graph scores were 620/883 originally, 632 with the
same evidence reviewed, and 648 with expanded review. Outside the 120-item
pilot (seed 42), expansion improved 538/763 to 559/763, clearing our
two-point gate. These are development diagnostics, not leaderboard scores.
The initial pilot used precomputed query embeddings; the full development
run used online embeddings and is the source of the archived breakdown.

We reused archived first-pass predictions and shared identical review requests
across methods. The 2,416 distinct public reviews cost an estimated $23.40
incrementally. Per-method estimates charge both calls at list rates, even for
shared responses. Graph median summed service time rose from 1.08 to 2.33 s
(p95 8.20 s reviewed), excluding auxiliary ranking and review replay.

See [review results](second-pass-report.json) and [development results](dev-review-report.json).

```sh
make replay-reviewed  # no paid inference; re-execute both archived stages
make demo-reviewed    # .local/review-test-audited.html
make dev-answers      # paid: 4 x 883 initial answers
make review-pilot     # paid: review 120 of those graph answers, two contexts
make dev-review       # paid: both contexts for all 883; reuses pilot cache
make second-pass      # paid: review the archived public first pass, not a fresh run
```

## Original public FinQA results

On 15 December 2026 we ran all 1,147 public questions on an EC2 t3.xlarge
using Claude Opus 4.6 through Bedrock. We checked every non-abstaining
program against the upstream FinQA executor. This is not a CodaLab submission.

| Retrieval | Correct | Execution | All evidence | Median retrieval | Median total |
|---|---:|---:|---:|---:|---:|
| Dense | 769 | 67.04% | 80.56% | 6.8 ms | 1.07 s |
| Fusion | 789 | 68.79% | 83.70% | 8.0 ms | 1.06 s |
| Table siblings | 812 | 70.79% | 85.44% | 8.0 ms | 1.06 s |
| Typed graph | 828 | 72.19% | 86.49% | 28.7 ms | 1.08 s |

The graph gained 73 answers and lost 14 against dense retrieval, a net
5.14 percentage points (95% paired excerpt bootstrap: 3.30 to 7.05).
Against siblings it gained 16 and lost none (+1.39 points, 0.69 to 2.20).
These intervals resample excerpts, not model reruns. A single run per method
does not separate model variability from retrieval effects. All four methods
together cost an estimated $42.37 in reader inference. See the [audit report](test-report.json).

## Review without inference

The review copy lets an analyst inspect each recorded calculation, compare
the four systems and filter for graph wins **or losses**. Select a source to
see its path and digest. Gold answers are shown for review, not used in retrieval.
This is an offline benchmark viewer, not a live query endpoint.

```sh
make replay       # rescore archived predictions with the upstream executor
make leaderboard  # also refresh the public CodaLab execution column
make demo         # build .local/review-test.html, no server required
```

The first two targets download the checksum-pinned upstream Python scorer
and run its `eval_program` function. The archive retains evidence IDs, graph
paths, executable steps, usage and timings, not filing excerpts or model prose.
Replay reconstructs evidence from the pinned source. It does not remeasure
latency, rerun retrieval or call a model. The demo uses a complete live run
when available and otherwise reads the archive.

## Run on EC2

We run tests and benchmarks on Linux EC2 instances with Docker Compose v2,
`uv`, Make, curl and OpenSSL. The first run downloads
Python 3.12 dependencies, the pinned FinQA data and quantized MiniLM model.
HydraDB listens on loopback ports 17687 and 19090. Data, token, traces and
embeddings stay in the ignored `.local/` directory.

```sh
make test     # EC2 unit tests, mocked Bedrock
make smoke    # five dev questions, Docker, no paid model
make dev      # 883 dev questions, five retrieval configurations
make verify   # audit dev traces and compare to docs/dev-recall.json
```

`make dev` writes `.local/dev-883-retrieval.jsonl`. All methods share the same
excerpt, header-aware rows, prose and cap of five items / 768 MiniLM tokens.
Dense cosine, reciprocal rank fusion, calibrated lexical/dense/year fusion,
simple sibling expansion and typed graph completion are separate comparisons.
Graph ranking retains two fusion seeds and boosts related rows, ratio totals,
requested reporting years and prior periods. The graph contains structure, not
gold answers. Non-numeric prose can also enter through ordinary retrieval.

**Development only:** 672/883 complete evidence sets for graph versus 589
dense, 604 RRF, 625 fusion and 653 siblings. These are all-gold retrieval
counts, not answer accuracy. We inspected dev failures and changed ranking.
`make verify` resamples the 299 excerpts (5,000 replicates, seed 42);
intervals are descriptive, not independent test evidence.

## Paid evaluation

Use a configured AWS profile with Bedrock Converse access in us-east-1.
Use the US Claude Opus 4.6 profile. Defaults are $5.50 input and $27.50
output per million tokens at the [Bedrock geo cross-region list rate](https://assets.claude.com/737dc651214ef0287cc30253c9ec06d81e285702.pdf).
Override `INPUT_USD_M` and `OUTPUT_USD_M` together if the rate changes.

```sh
make setup db
.venv/bin/python -m ledgerlens.run --live --limit 5 --prices 5.50 27.50
make eval LIVE=1  # paid: all three stages from local inputs
make report  # audit a completed live run again without inference
```

The pilot makes 20 paid requests. `make eval-first` runs dense, fusion, siblings and
graph on all 1,147 [public FinQA test questions](https://github.com/czyssrs/FinQA)
(4,588 model requests before retries). It sends selected public evidence and
questions to Bedrock. Identical runs resume from per-request files with the
original timings. Use a fresh checkout for a fully uncached rerun.

`make eval LIVE=1` runs that first pass and then consumes the new local
`finqa-run.jsonl` and `review-decisions.jsonl` in sequence, not the published
archives. It scores the resulting graph programs into `submission-live.zip`
without uploading them. The original run's estimated charges after sharing
requests were $42.37 + $23.40 + $21.26 across the three stages. New model
outputs, costs and timings can differ. Save the `.local/` reports before
replaying, since both modes use the same report filenames.

The live reader uses up to **10 items / 1,280 MiniLM tokens** per method
before adding numeric reference IDs. This differs from the five-item dev
retrieval diagnostic. All four runs use the same capped evidence selection,
source-order serialization, reader prompt, temperature zero, 512-token output
limit, arithmetic and refusal checks. The model emits references, not a final
number. We selected the reader and budget on development questions only.

Scoring compares final values rounded to five decimals or yes/no against
`exe_ans`, not program equivalence or a private leaderboard submission. An
invalid program or refusal counts as incorrect. Live output includes estimated
reader charges, token counts, latency and evidence paths. Timing sums online
query embedding, ranking, traversal where applicable, and reader/replay,
excluding document indexing and client queue time. Estimates exclude EC2,
storage, taxes and retries not in the response's usage counters. Ingestion
uses a local CPU encoder and deterministic SelfGraph extraction, with no LLM bill.
Source offsets refer to serialized evidence, not PDF coordinates. A matching
number does not establish that the model chose the correct period or units.

## Reading the leaderboard

Compare only execution accuracy with the [public test results](https://codalab.lisn.upsaclay.fr/competitions/1846/results/2858).
The snapshot is from 15 December 2026. It is not a private-test result or a
ranking across all published research. A local run is not an official submission.

The [May 11 release](https://github.com/czyssrs/FinQA/tree/b2eaa7156acb7d12fecc7386b92dd4bf82f9cc52)
had 1,050 questions. The [June 6 release](https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742)
has 1,147. At two decimals, 792/1,050 rounds to the displayed 75.43%, but
no integer numerator over 1,147 does. We do not know each entrant's exact
denominator. The report therefore shows a historical cross-check using the
same predictions after verifying every shared question, excerpt and label.
The full 1,147 remain primary; we never choose the better of the two.

See the [execution plan](plan/ledgerlens.md) for the original experiment
design and commercial hypothesis.
