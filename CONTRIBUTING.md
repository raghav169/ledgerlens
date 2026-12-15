# Contributing to LedgerLens

Thanks for helping. LedgerLens is a benchmark-driven project, so every change
must keep the published numbers reproducible.

## Before you start

- Open an issue describing the bug or idea before sending a large pull request.
- Run benchmarks and tests on Linux **AWS EC2**, as described in the
  [Quickstart](README.md#quickstart) and [runbook](docs/release.md).

## Development setup

```sh
git clone https://github.com/raghav169/ledgerlens.git
cd ledgerlens
make test        # unit tests
make benchmark   # replay all published stages and compare reports byte for byte
```

`make eval` needs Docker for HydraDB. `make eval LIVE=1` runs **paid** Bedrock
inference; do not run it unless your change needs fresh model outputs.

## Rules for benchmark changes

- Tune only on the FinQA training or development splits. Never tune on test results.
- Report complete test-set runs only, with cost and latency per question.
- Keep baselines fair: same text, reader, prompt and evidence budget.
- If a change moves a published number, update the report files and README in
  the same pull request and explain why.

## What not to commit

- Credentials, API keys, cloud account identifiers or profile names.
- Raw filing excerpts, model prose or generated HTML viewers (they stay under `.local/`).

## Pull requests

- Keep each pull request focused on one change.
- Run `make test` and `uvx ruff check . && uvx ruff format --check .` before pushing.
- Describe what changed, why, and which commands you ran to verify it.

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
