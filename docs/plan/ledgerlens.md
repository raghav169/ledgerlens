# LedgerLens | execution plan, 15 December 2026

Solo, deadline 16:00 IST. Prove a calculation from the report a credit analyst
is reviewing. Show the operands, source rows, retrieval paths and replayable
arithmetic. Do not claim full filing search or temporal supersession.

## Evidence contract

Use [FinQA public test](https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742)
(1,147 questions, 380 supplied excerpts), not the private leaderboard or a
custom ECT-QA split. Tune on 883 dev questions only. Excerpt-scoped retrieval:
allow only pre_text, post_text, table and page identity into indexing, and
question into querying. Do not ingest supplied retrieval results, gold programs,
labels or evidence. Keep header row 0 addressable. Check content digests.

## Retrieval experiments

- Compare reciprocal rank fusion with confidence-scaled BM25, bounded cosine
  and explicit reporting years. Scope exact search to the supplied excerpt.
- Use SelfGraph to extract schedules and disclosures. Traverse their typed
  relationships in HydraDB and compare against untyped sibling expansion.
- Check immutable page revisions, evidence digests and operand spans.
  Verify summary counts from individual question traces. Run on AWS EC2.

## Gates (IST)

1. By 13:00: pinned corpus, shared serialization and budgets. Compare A dense,
   B BM25+dense RRF, C score fusion, D C plus naive table siblings. Report
   all-gold recall; earlier in-memory probe was not an answer benchmark.
2. By 13:45: E SelfGraph custom text extractor -> HydraDB typed evidence
   paths. Complete denominator and period evidence, not just more siblings.
   Compare E to C and D. Inspect losses as well as recoveries. Fail on empty
   graph reads. Check numeric spans and replay operations. No claim that an
   intact citation proves metric, scale or currency compatibility.
3. Before 14:05: test a shared Bedrock reader on dev; measure throughput and
   freeze config. Prioritize A/C/E with identical prompt, reader, token cap,
   executor and refusal rules. F whole excerpt is a separately labelled
   control if time permits. Never use test to select weights.
4. By 15:15: run frozen public test. Count invalid/abstained answers as wrong.
   Compare execution to exe_ans (round final numeric results to 5 decimals);
   audit differences against upstream evaluator. Record all-gold, paired
   page-cluster bootstrap, live retrieval and end-to-end p50/p95, tokens,
   USD/question and separate indexing costs. Do not time cached answers.
5. By 15:45: verify clean rerun, demo a real baseline miss and a failure,
   show a reviewer checking one calculation. Reserve 15 minutes for submission.

Buyer hypothesis: boutique credit research teams reviewing reported figures.
Pilot one recurring debt schedule review; measure reviewer minutes and errors
against their existing spreadsheet. Test $149/seat/month; not validated demand.
Cut hosting, uploads, extra models and bonus prizes before cutting evaluation.
