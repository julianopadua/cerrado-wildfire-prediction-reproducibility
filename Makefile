# Makefile
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

.DEFAULT_GOAL := help

PYTHON ?= python3
VENV_DIR ?= .venv
VENV_PY := $(VENV_DIR)/bin/python
RUN_PY := $(if $(wildcard $(VENV_PY)),$(VENV_PY),$(PYTHON))
STAGE ?= 1
MODEL ?= random_forest
SEED ?= 42

.PHONY: help setup doctor smoke test fetch-boundaries ingest-bdq ingest-cnuc fetch-landcover fetch-elevation refine-positives sample-absences sample-aoi-test extract extract-test preprocess preprocess-test audit audit-all train eval report figures

help:
	@printf '%s\n' \
		'Available targets:' \
		'  make setup' \
		'  make doctor' \
		'  make smoke' \
		'  make test' \
		'  make fetch-boundaries' \
		'  make ingest-bdq' \
		'  make ingest-cnuc' \
		'  make fetch-landcover' \
		'  make fetch-elevation' \
		'  make refine-positives' \
		'  make sample-absences' \
		'  make sample-aoi-test' \
		'  make extract STAGE=1' \
		'  make extract-test STAGE=1' \
		'  make preprocess STAGE=1' \
		'  make preprocess-test STAGE=1' \
		'  make audit STAGE=1' \
		'  make audit-all' \
		'  make train STAGE=1 MODEL=random_forest' \
		'  make eval STAGE=1 MODEL=random_forest' \
		'  make report' \
		'  make figures'

setup:
	$(PYTHON) -m venv $(VENV_DIR)
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -r requirements.txt

doctor:
	MPLCONFIGDIR=.mplconfig CERRADO_DISABLE_FILE_LOG=1 $(RUN_PY) -m src.pipelines.doctor --config config/config.yaml

smoke:
	MPLCONFIGDIR=.mplconfig CERRADO_DISABLE_FILE_LOG=1 $(RUN_PY) -m src.pipelines.smoke --config config/config.yaml

test:
	MPLCONFIGDIR=.mplconfig CERRADO_DISABLE_FILE_LOG=1 $(RUN_PY) -m pytest -q

fetch-boundaries:
	$(RUN_PY) -m src.data.fetch_boundaries --config config/config.yaml

ingest-bdq:
	$(RUN_PY) -m src.data.bdqueimadas_downloader --config config/config.yaml

ingest-cnuc:
	$(RUN_PY) -m src.data.cnuc_downloader --config config/config.yaml

fetch-landcover:
	$(RUN_PY) -m src.data.fetch_landcover --config config/config.yaml

fetch-elevation:
	$(RUN_PY) -m src.data.fetch_elevation --config config/config.yaml

refine-positives:
	$(RUN_PY) -m src.data.refine_positives --config config/config.yaml

sample-absences:
	$(RUN_PY) -m src.data.sample_absences --config config/config.yaml

sample-aoi-test:
	$(RUN_PY) -m src.data.sample_aoi_absences --config config/config.yaml

extract:
	$(RUN_PY) -m src.pipelines.extract --stage $(STAGE) --target train --config config/config.yaml

extract-test:
	$(RUN_PY) -m src.pipelines.extract --stage $(STAGE) --target aoi_test --config config/config.yaml

preprocess:
	$(RUN_PY) -m src.pipelines.preprocess --stage $(STAGE) --target train --config config/config.yaml

preprocess-test:
	$(RUN_PY) -m src.pipelines.preprocess --stage $(STAGE) --target aoi_test --config config/config.yaml

audit:
	$(RUN_PY) -m src.auditing.audit_gee_samples --stage $(STAGE) --config config/config.yaml
	$(RUN_PY) -m src.auditing.ablation_audit --report-dir reports/audits

audit-all:
	$(RUN_PY) -m src.auditing.ablation_audit --report-dir reports/audits
	$(RUN_PY) -m src.auditing.dataset_audit --glob "data/processed/*.parquet" --output reports/audits/dataset_audit.json

train:
	$(RUN_PY) -m src.pipelines.train --stage $(STAGE) --model $(MODEL) --seed $(SEED)

eval:
	$(RUN_PY) -m src.pipelines.evaluate --stage $(STAGE) --model $(MODEL) --seed $(SEED)

report:
	$(RUN_PY) -m src.evaluation.reporting --eval-dir reports/evaluations --out reports/evaluations/summary.csv

figures:
	$(RUN_PY) -m src.visualization.stage_metric_trends --eval-dir reports/evaluations --out-dir reports/figures/stage_metric_trends
