export LOCAL_UID := $(shell id -u)
export LOCAL_GID := $(shell id -g)
PY = .venv/bin/python
INPUT_USD_M ?= 5.50
OUTPUT_USD_M ?= 27.50
WORKERS ?= 24
HEALTH_PORT ?= 19090
.PHONY: setup db smoke dev test eval eval-first controls verify report leaderboard demo replay
setup:
	uv sync --frozen
db:
	mkdir -p .local/db
	@umask 077; test -s .local/token || openssl rand -hex 24 > .local/token
	docker compose up -d
	curl -fsS --retry-all-errors --retry 8 --retry-delay 1 http://127.0.0.1:$(HEALTH_PORT)/readyz
smoke: setup db
	$(PY) -m ledgerlens.run --limit 5
dev: setup db
	$(PY) -m ledgerlens.run
verify: setup
	$(PY) -m ledgerlens.verify
test: setup
	$(PY) -m unittest -v
ifeq ($(LIVE),1)
eval: eval-first
	uv run --frozen python -m ledgerlens.second_pass --live --from-local --prices $(INPUT_USD_M) $(OUTPUT_USD_M)
	uv run --frozen python -m ledgerlens.consensus_test_run --live --from-local --prices $(INPUT_USD_M) $(OUTPUT_USD_M)
	uv run --frozen python -m ledgerlens.submission --from-local
else
eval: rerank benchmark controls submission
endif
controls: setup
	$(PY) -m ledgerlens.controls
eval-first: setup db
	@test -n "$(INPUT_USD_M)" && test -n "$(OUTPUT_USD_M)" || (echo "Set INPUT_USD_M and OUTPUT_USD_M for paid Bedrock evaluation"; exit 1)
	$(PY) -u -m ledgerlens.run --split test --live --prices $(INPUT_USD_M) $(OUTPUT_USD_M) --workers $(WORKERS)
	$(MAKE) report
report leaderboard replay:
	uv run --frozen python -m ledgerlens.report --prices $(INPUT_USD_M) $(OUTPUT_USD_M) $(if $(filter leaderboard,$@),--refresh) $(if $(filter replay,$@),--replay)
	$(if $(filter leaderboard,$@),uv run --frozen python -m ledgerlens.second_pass --refresh)
demo: setup
	$(PY) -m ledgerlens.demo

.PHONY: dev-answers dev-review review-pilot second-pass replay-reviewed demo-reviewed
dev-answers: setup db
	$(PY) -u -m ledgerlens.run --live --prices 5.50 27.50 --workers $(WORKERS)
review-pilot: setup
	$(PY) -u -m ledgerlens.review --workers $(WORKERS) --pilot
dev-review: setup
	$(PY) -u -m ledgerlens.review --workers $(WORKERS)
	uv run --frozen python -m ledgerlens.review_metrics
second-pass replay-reviewed:
	uv run --frozen python -u -m ledgerlens.second_pass $(if $(filter second-pass,$@),--live --refresh)
demo-reviewed: setup
	$(PY) -m ledgerlens.demo --reviewed

.PHONY: consensus-pilot consensus-dev consensus-public consensus-replay
consensus-pilot consensus-dev:
	uv run --frozen python -m ledgerlens.consensus --wide $(if $(filter consensus-pilot,$@),--pilot)
consensus-public consensus-replay:
	uv run --frozen python -u -m ledgerlens.consensus_test_run $(if $(filter consensus-public,$@),--live --refresh)

.PHONY: rerank benchmark submission judge-dev demo-consensus
rerank: setup db
	$(PY) -m ledgerlens.run --split test --check-archive
benchmark: replay replay-reviewed consensus-replay
	cmp docs/test-report.json .local/replayed-report.json
	cmp docs/second-pass-report.json .local/second-pass-report.json
	cmp docs/consensus-report.json .local/consensus-report.json
submission: consensus-replay
	uv run --frozen python -m ledgerlens.submission
judge-dev:
	uv run --frozen python -m ledgerlens.judge_dev --live
demo-consensus: setup
	$(PY) -m ledgerlens.demo --consensus

app: setup db
	BOLT_PORT=$(BOLT_PORT) uv run --frozen python -m ledgerlens.app
