# LedgerLens release runbook

This is a reproducible EC2 benchmark and offline analyst viewer, not a public
web service. The viewer contains upstream excerpts and gold answers. Keep it
local. Publish only the source, aggregate results and compact execution traces.

## Verify the release

Use a fresh Linux EC2 checkout. Python 3.12 is selected by `uv`. Allow outbound
access for dependencies, GitHub data and the pinned evaluator. Live retrieval
also downloads the MiniLM model and the HydraDB container.

```sh
make test
make eval
make demo-consensus
```

`make eval` combines `rerank`, `benchmark`, `controls` and `submission`.
It does not call Bedrock. Use `make benchmark` alone to skip Docker and
verify just the archived reader runs. `benchmark` fails if a report differs from the
checked-in results. `rerank` uses online question embeddings and a 10-item,
1,280-token budget. It checks all four strategies against the original
evidence order and content, not against timings. Neither target buys model
calls. `make eval LIVE=1` is a separate, paid run. See the
[inference instructions](benchmark.md#paid-evaluation) before running it.

For a second checkout on the same host, set `export BOLT_PORT=27687 HEALTH_PORT=29090`
before starting the database and keep those variables set for subsequent runs.
Use a distinct Compose project per checkout. Never expose the plaintext Bolt
or readiness ports publicly. Check `curl -fsS http://127.0.0.1:${HEALTH_PORT:-19090}/readyz`.
To stop the service without deleting the local data, use `docker compose stop`.
For rollback, stop the candidate and use the previous checkout and its own data.

In the viewer, choose a graph win, switch to Dense, then inspect a graph loss.
Check the literal highlights, arithmetic, path and source digest. An `excerpt`
or `auxiliary` path identifies extra reader context, not a graph traversal.
An exact answer match does not certify the financial interpretation.

## Public FinQA upload

Run `make submission` on EC2. This replays the frozen consensus comparison,
checks the complete ordered ID list, runs the upstream execution and program
scorer and writes `.local/submission.zip`. The only entry is `predictions.json`
with `id` and `predicted` token arrays ending in `EOF`. Abstentions stay in the
denominator. The ZIP contains no labels, credentials, source documents or code.

Use the [public competition](https://codalab.lisn.upsaclay.fr/competitions/1846)
under Participate, after reviewing the terms and authenticating. Upload the
ZIP, not the repository. Verify the remote score before claiming a rank.
The private challenge uses different data. Do not submit this ZIP there.
