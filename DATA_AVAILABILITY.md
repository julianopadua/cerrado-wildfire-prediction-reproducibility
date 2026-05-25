# Data Availability

This repository contains code and documentation only. It is designed to rebuild the study data from public sources, but it does not version generated data or model artifacts.

## Artifact Classes

| Class | Path | Tracked here | Notes |
|---|---|---:|---|
| Raw data | `data/raw/` | No | Source downloads, manual IDE-Sisema ZIPs, and GEE exports. |
| Interim data | `data/interim/` | No | Refined positives, AOI layers, sampling intermediates, and audit inputs. |
| Processed modeling tables | `data/processed/` | No | Stage parquets for training and AOI testing. |
| Evaluation artifacts | `reports/evaluations/` and `reports/audits/` | No | JSON reports, audit summaries, and derived tables. |
| Figures | `reports/figures/` | No | Curves, SHAP plots, maps, stage trends, and workflow figures. |
| Models | `models/trained/` and `models/artifacts/` | No | Trained estimators, feature importances, SHAP values, and related files. |

Each generated directory keeps only a `.gitkeep` file so the expected layout is visible.

## Processed Releases

Processed data and trained models can be distributed separately through a release, Zenodo, OSF, Supabase Storage, or another archival channel. If such a bundle is available, place it in the same directory layout shown above. With processed parquets and models in place, you can run:

```bash
make audit-all
make eval STAGE=4 MODEL=random_forest
make report
make figures
```

You can also rerun `make train` from processed parquets without rebuilding raw or GEE-derived inputs.

## Data Terms

The MIT license in this repository applies to code only. Raw data, derived data, figures, and models may be subject to the original source terms, Earth Engine terms, and attribution requirements listed in `DATA_SOURCES.md`.

