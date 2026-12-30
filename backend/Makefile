.PHONY: run test lint verify costs seed console clips reset-demo

run:     ## start the call server on :7860
	CLIPS_VOICE_SET=$${CLIPS_VOICE_SET-kokoro-ef_dora} uv run python -m app.server

clips:   ## rebuild a clip set after make seed (only PAID=1 spends credits on a hosted voice)
	uv run python -m scripts.clips $(if $(VOICE_SET),--voice-set $(VOICE_SET),) $(if $(filter-out 1,$(PAID)),,$(if $(PAID),--paid,))

console: ## start the private console API on 127.0.0.1:7861
	uv run python -m app.console_api

test:
	uv run pytest -q
	node --test tests/js/

lint:
	uv run ruff check .
	uv run ruff format --check .

verify: lint test

seed:    ## rebuild data/clinic.db from the static catalogue
	uv run python -m seed.build $(if $(ANCHOR),--anchor $(ANCHOR),)

costs:   ## cost and latency per call from data/calls/
	uv run python -m scripts.call_costs

.PHONY: evals
MAX_USD ?= 1.50
evals:
	@test "$(LIVE)" = 1 || { echo "Real models require LIVE=1"; exit 2; }
	uv run python -m evals.run --live --max-usd $(MAX_USD)

.PHONY: audio-evals
audio-evals:  ## ten scenarios through the real voice pipeline (paid: LIVE=1, capped by MAX_USD)
	@test "$(LIVE)" = 1 || { echo "Real models require LIVE=1"; exit 2; }
	CLIPS_VOICE_SET=$${CLIPS_VOICE_SET-kokoro-ef_dora} uv run python -m evals.audio_run --live --max-usd $(MAX_USD)

reset-demo:  ## restore seeded appointments without purging call data
	uv run python -m scripts.reset_demo
