# Google Earth Engine Setup

Several workflow stages require Google Earth Engine (GEE). The quick checks do not contact GEE.

## Authentication

Install the dependencies, then authenticate:

```bash
make setup
.venv/bin/earthengine authenticate
```

Create or select a Google Cloud project that has Earth Engine access. Put the project ID in `config/config.yaml`:

```yaml
gee:
  cloud_project: your-gcp-project-id
```

## Required Public Datasets

The extraction code uses these Earth Engine datasets:

- `ECMWF/ERA5_LAND/DAILY_AGGR`
- `MODIS/061/MOD13Q1`
- `MODIS/061/MOD09GA`
- `MODIS/061/MOD11A1`
- `USGS/SRTMGL1_003`
- `ESA/WorldCover/v200`
- `projects/mapbiomas-public/assets/brazil/lulc/collection9/mapbiomas_collection90_integration_v1`

MapBiomas Collection 9 is kept for reproducibility with the paper workflow.

## User Assets

Create or upload these assets in your Earth Engine account, then replace the placeholders in `config/config.yaml`:

- `gee.assets.aoi`
- `gee.assets.cerrado_mg_mask`
- `gee.assets.training_points`
- `gee.assets.aoi_test_points`

Placeholder asset IDs contain `YOUR_GCP_PROJECT_ID`. `make doctor` warns if they have not been changed.

## GEE Targets

These targets depend on GEE:

```bash
make fetch-landcover
make extract STAGE=1
make extract STAGE=2
make extract STAGE=3
make extract STAGE=4
make extract-test STAGE=1
make extract-test STAGE=2
make extract-test STAGE=3
make extract-test STAGE=4
```

Stage 4 history extraction can be long because it samples temporal windows for EWMA features.

## Manual Inputs Before GEE

Upload the final study mask and point tables only after local sampling and audit steps have passed. The extraction code expects GEE assets, not local shapefile reads inside the extraction task.

