PY ?= python3
export PYTHONPATH := src:.

.PHONY: help setup fixtures test ingest index eval calibrate report demo all clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n",$$1,$$2}'

setup:      ## install dependencies
	pip install -r requirements.txt

fixtures:   ## regenerate synthetic test PDFs (NOT the real corpus)
	$(PY) scripts/make_fixtures.py tests/fixtures

test:       ## run the test suite (no API key needed)
	$(PY) -m pytest tests -q

ingest:     ## PDFs -> chunks
	$(PY) -m ticker.cli ingest

index:      ## chunks -> BM25 + dense indexes
	$(PY) -m ticker.cli index

eval:       ## run all suites under both gate policies
	$(PY) -m ticker.cli eval --suite all --gates annotate,redact

calibrate:  ## judge vs human agreement, dev/holdout
	$(PY) -m ticker.cli calibrate

report:     ## render reports/REPORT.md
	$(PY) -m ticker.cli report

demo:       ## scripted walkthrough for the demo recording
	$(PY) -m ticker.cli demo

all: ingest index eval calibrate report  ## the whole pipeline

clean:
	rm -rf data/processed data/index reports/eval_runs reports/context.json
