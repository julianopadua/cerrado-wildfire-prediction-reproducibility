# Cerrado Wildfire Prediction Reproducibility

This repository reproduces the public workflow for the Cerrado wildfire occurrence study: active-fire positives, rule-based pseudo-absences, dedicated AOI test sets, staged Google Earth Engine covariate extraction, processed ablation tables, model evaluation, and selected figures.

![Workflow diagram](assets/figures/202605-paper-diagram.png)

## Table of Contents

- [Scope](#scope)
- [Repository Guide](#repository-guide)
- [What Is Publicly Reproducible](#what-is-publicly-reproducible)
- [Quick Start](#quick-start)
- [Main Workflow](#main-workflow)
- [Expected Outputs](#expected-outputs)
- [More Documentation](#more-documentation)

## Scope

The workflow targets two protected areas in Minas Gerais Cerrado:

- Parque Estadual do Pau Furado and its Zona de Amortecimento.
- Parque Estadual da Serra do Cabral and its Zona de Amortecimento.

The study period is 2019-01-01 through 2025-12-31. The modeling design uses four nested stages:

1. Atmospheric baseline from ERA5-Land.
2. Surface fusion with MODIS NDVI, NDWI, and LST.
3. Static spatial fusion with topography and built-up proximity.
4. Light temporal fusion with causal EWMA lags.

## Repository Guide

Use this README as the short entry point. The other Markdown files hold the details needed before running long jobs:

- `DATA_SOURCES.md`: official source URLs, access mode, dataset role, version notes, and terms notes.
- `DATA_AVAILABILITY.md`: what is tracked here, what is generated locally, and how external processed-data bundles should be laid out.
- `GEE_SETUP.md`: Earth Engine authentication, required public datasets, user asset placeholders, and GEE-dependent commands.
- `LICENSE`: MIT license for code. Data remain subject to the original source terms.

For code and configuration:

- `config/config.yaml`: study period, AOIs, source paths, GEE placeholders, sampling parameters, stage outputs, and modeling settings.
- `Makefile`: the supported command interface for setup, data preparation, extraction, preprocessing, audits, training, evaluation, and figures.
- `src/`: reproducibility workflow modules.
- `tests/`: quick checks that do not rebuild the dataset.

## What Is Publicly Reproducible

From public sources and a configured Earth Engine account, you can rebuild:

- BDQueimadas positive fire detections.
- Cerrado-MG study mask and administrative boundaries.
- CNUC conservation-unit reference layer.
- Manual IDE-Sisema UC and ZA layers for the two AOIs.
- Pseudo-absence samples and AOI test samples.
- GEE covariate tables for stages 1 to 4.
- Processed modeling tables, audits, model fits, evaluation reports, and figures.

Some steps are long and depend on external services. GEE extraction, Stage 4 history windows, full training, and full figure regeneration are not quick checks.

## Quick Start

```bash
make setup
make doctor
make smoke
make test
```

Edit `config/config.yaml` before any real data build. Replace `YOUR_GCP_PROJECT_ID` and all `projects/YOUR_GCP_PROJECT_ID/assets/...` placeholders with assets you created in Earth Engine.

## Main Workflow

```bash
make fetch-boundaries
make ingest-bdq
make ingest-cnuc
make fetch-landcover
make fetch-elevation
make refine-positives
make sample-absences
make sample-aoi-test
make extract STAGE=1
make extract-test STAGE=1
make preprocess STAGE=1
make preprocess-test STAGE=1
make audit STAGE=1
make train STAGE=1 MODEL=random_forest
make eval STAGE=1 MODEL=random_forest
make report
make figures
```

Run the same stage targets with `STAGE=2`, `STAGE=3`, and `STAGE=4`. Stage 4 requires the GEE history extraction and then local EWMA feature construction.

## Expected Outputs

- `data/raw/`: downloaded source files and GEE exports.
- `data/interim/`: refined positives, AOI layers, and sampling intermediates.
- `data/processed/`: `stage{1..4}.parquet` and `stage{1..4}_aoi_test.parquet`.
- `reports/audits/`: JSON and text audit reports.
- `reports/evaluations/`: model evaluation JSON files.
- `reports/figures/`: curves, SHAP summaries, stage trends, and maps.
- `models/trained/`: trained model artifacts.
- `models/artifacts/`: feature importance and SHAP artifacts.

## More Documentation

Read `DATA_SOURCES.md` before downloading or redistributing any data. It lists each public source, the official URL, access path, version or asset used, and terms notes.

Read `DATA_AVAILABILITY.md` if you are using a processed-data release instead of rebuilding from raw sources. It explains how to place raw, interim, processed, evaluation, figure, and model artifacts.

Read `GEE_SETUP.md` before running any Earth Engine target. It explains authentication, required datasets, asset placeholders, and which commands can take a long time.
