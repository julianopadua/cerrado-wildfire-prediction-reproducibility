# Cerrado Wildfire Prediction Reproducibility

This repository reproduces the public workflow for the Cerrado wildfire occurrence study: active-fire positives, rule-based pseudo-absences, dedicated AOI test sets, staged Google Earth Engine covariate extraction, processed ablation tables, model evaluation, and selected figures.

## Scope

The workflow targets two protected areas in Minas Gerais Cerrado:

- Parque Estadual do Pau Furado and its Zona de Amortecimento.
- Parque Estadual da Serra do Cabral and its Zona de Amortecimento.

The study period is 2019-01-01 through 2025-12-31. The modeling design uses four nested stages:

1. Atmospheric baseline from ERA5-Land.
2. Surface fusion with MODIS NDVI, NDWI, and LST.
3. Static spatial fusion with topography and built-up proximity.
4. Light temporal fusion with causal EWMA lags.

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

## Data Notes

See `DATA_SOURCES.md` for source URLs, access paths, and terms notes. See `DATA_AVAILABILITY.md` for how raw, interim, processed, evaluation, figure, and model artifacts are separated.

## GEE Notes

See `GEE_SETUP.md` for authentication, required public datasets, asset placeholders, and long-running targets.

