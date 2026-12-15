# Independent cell-view reader

The earlier reviewed graph run is the baseline. This
iteration tests whether a separately generated program can fix it. It uses
more context and inference, not a change to the SelfGraph extractor or HydraDB.

## What the leaderboard measures

The [public board](https://codalab.lisn.upsaclay.fr/competitions/1846/results/2858)
lists wbin, team [MASK], with 75.43 execution and 73.71 program accuracy.
[The organizers](https://finqasite.github.io/challenge.html) identify [MASK]
as Nanjing University and runner-up to Ant Risk AI on the challenge, which
used the private test for final evaluation.

[Wang et al., Table 2](https://arxiv.org/pdf/2206.08506) reports precisely
75.43/73.71 for **FinQANet (Gold cell)**, where the correct cells were given.
The second displayed pair 70.00/68.76 also matches their gold-row experiment.
These matches are strong clues, not proof of how particular submissions ran.
Do not describe the board as a verified end-to-end ranking. The paper reports
68.00/65.21 for its public end-to-end ensemble, not 75.43. Section 3.1 says
1,147 test questions; we cannot determine the actual scoring denominator for
each historical entry. The abstract and Table 3 disagree on private accuracy.

The paper used trained row and cell retrievers, FinQANet and UniLM generators,
and a selector based on executability, loss and beam score. Row-only beat
cell-only for FinQANet (63.90 vs 62.94); their combination reached 66.34.
We test complementary views, not a reproduction of these trained models.

- [Case-based financial QA, sections 4.1-4.2](https://arxiv.org/pdf/2405.13044):
  retrieve example solutions. Our approximation uses sparse question similarity
  on the pinned FinQA train set, excludes the same page, masks digits and
  supplies only question patterns and operation names. No dev/test program
  is a demonstration. The original system trains a case retriever.
- [Data-centric compilation, sections 3.4 and 4.1.2](https://arxiv.org/pdf/2605.31064):
  separate evidence decisions from symbolic execution. Their 84.66 result
  uses 1% tolerance. Our replay instead uses upstream `eval_program` and exact
  `exe_ans` equality after rounding, so those figures are not interchangeable.

## Procedure and limitations

1. Reconstruct the reviewed answer from archived evidence keys and decisions.
2. Number the supplied excerpt before projecting table columns onto requested
   years. Preserve neighboring prior years for change questions. Preserve
   unmatched rows and prose. This is deterministic column filtering, not a
   learned cell retriever. No new data enters the database.
3. Generate an alternative with Opus 4.6 without seeing the draft. Only
   visible operand IDs can be cited. Independently execute the program.
4. If the candidate executes and differs, give the same model both programs
   and the unfiltered excerpt. Rebind draft IDs by source and offsets. Switch
   only on a complete response with one final decision naming an operand in B.
   Otherwise keep A. This checks membership, not semantic correctness.
5. Score all questions, including abstentions. The same alternative is shared
   across retrieval methods. The model and source data are shared, so the
   two readers are not statistically independent. This tests a larger-context
   system; compare it with the standalone alternative, not just the old reader.

## Development log

The 120-item pilot uses Python seed 42. On the original evidence, the initial
selector dropped from 89 to 86 correct; seven of 15 decisions hit the token
limit. The wider trial reached just 649/883 versus 648 because 116 of 122
disagreement calls were truncated. We increased the allowance from 32 to
768 tokens and validated the final decision line, reusing the candidate programs.
Six decisions still hit the limit. The corrected system reached 682/883
(44 wins, 10 losses), and the independent reader alone reached 671.

The promotion rule was at least +1.5 points outside the pilot. The corrected
selector reached 591 vs 559 out of 763 (+4.19 points). This was development,
not a holdout: we had already seen aggregate performance and truncation on
those questions. The original public benchmark was also known before this
follow-up. No public test examples were used for tuning.

The pilot was sampled by question, not filing. As a post hoc diagnostic we
also excluded every company/year represented in the pilot. On the remaining
432 questions there were 20 wins and three losses over the reviewed graph
baseline (323 vs 306 correct). No subset of development is a fresh test.

## Follow-up selector check (development only)

We kept the same proposals for 883 questions and repeated only 122 disputes.
Of these, 65 had two executable programs with exactly one correct answer.
We required at least 51 correct picks on those 65 (eight more than the frozen
selector) and no more than ten switches away from correct reviewed answers.

| Selector | Correct / 883 | Picks / 65 | Wrong switches |
|---|---:|---:|---:|
| Frozen | 682 | 43 | 10 |
| 2,000 token limit | 684 | 45 | 12 |
| Add resolved sources and results | 682 | 43 | 12 |
| Also hide provenance and hash-shuffle sides | 674 | 37 | 10 |

None qualified. The new calls cost an estimated $7.87 total and none truncated.
The [development report](judge-dev.json) counts only new requests for the
three variants. `make judge-dev` requires the original local development
answers, reviews and proposals. It is not a replay target for a fresh clone.
The separate `--revised` development options in `review` and `consensus`
are experimental, not the settings behind any reported public score.

## Frozen public run

| Initial path | Correct / 1,147 | Execution accuracy |
|---|---:|---:|
| Independent excerpt program, without a prior draft | 877 | 76.46% |
| Reviewed dense seed + selector | 894 | 77.94% |
| Reviewed fusion seed + selector | 894 | 77.94% |
| Reviewed table siblings + selector | 892 | 77.77% |
| Reviewed graph + selector | 895 | 78.03% |

The graph combination was 44 answers ahead of the previous reviewed graph
(59 wins, 15 losses; +3.84 points, paired 95% excerpt bootstrap 2.24 to
5.49) and 18 ahead of the standalone excerpt reader. But it was only one
ahead of the dense combination (+0.09 points, interval -0.53 to 0.72).
**The result supports an accuracy gain from the combined procedure, not a
reliable graph-specific advantage in this configuration.** The earlier
bounded-context graph comparisons answer a different question. No CodaLab
submission was made. The 1,050-question historical subset scored 810/1,050.

The 1,403 unique additional public requests cost an estimated $21.26 after
sharing identical prompts. The graph path at full unshared list rates across
all stages was about $0.035/question and 4.75 s median summed service time
(16.01 s p95). This is not the lower-cost default. See [report](consensus-report.json).

The decision archive records selection outcomes, not private model prose.
Replay checks visible IDs, operand membership, switch consistency and upstream
execution. Cache audit additionally regenerates decisions from the original
local responses. Neither artifact is a provider-signed attestation.

## Reproduction on EC2

`make consensus-replay` replays the research archive against the original
two stages and the official executor, with no paid model. For development,
use a separate EC2 instance or isolated Docker ports to run `make dev-answers`
and `make dev-review` first if their local development traces are absent.
`make consensus-pilot` and `make consensus-dev` use paid Bedrock inference.
`make consensus-public` invokes the new reader on the frozen public archive
and refreshes the board. It writes only under `.local/`. Full prompt hashes
cache requests, including identical prompts shared across systems. Reported
service time sums archived timings and extra calls, not wall time or local
processing. Rates are estimates, excluding compute, taxes and unreported retries.
