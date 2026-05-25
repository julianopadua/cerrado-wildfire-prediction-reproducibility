# src/data/gee_extractor.py
"""GEE covariate extraction for Phase 1 spatiotemporal samples.

Stage 1 (atmospheric baseline) pulls daily aggregates of:

  - temperature_2m
  - dewpoint_temperature_2m
  - u_component_of_wind_10m
  - v_component_of_wind_10m
  - total_precipitation_sum

from ECMWF/ERA5_LAND/DAILY_AGGR. The extraction is batched **per calendar
day**: for every date in `data/interim/spatiotemporal_samples.parquet` we
load that day's image and call `sampleRegions` over the day's points, in
chunks of `stage1.gee_sample_chunk_size`. The result is appended to a
year-sharded parquet so a partial run never loses work.

Memory: the resident set holds one day at a time. Each year shard ends up
under ~5 MB on disk; total ~30 MB.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.utils.logging import get_logger

logger = get_logger(__name__)


STAGE_NAMES = {
    1: "stage1_atmospheric",
    2: "stage2_surface",
    3: "stage3_topography",
    4: "stage4_temporal",
}
DEFAULT_BANDS = (
    "temperature_2m",
    "dewpoint_temperature_2m",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "total_precipitation_sum",
)
SURFACE_BANDS = ("ndvi", "ndwi", "lst")
SURFACE_AGE_BANDS = ("ndvi_age_days", "ndwi_age_days", "lst_age_days")
SURFACE_RAW_BANDS = (*SURFACE_BANDS, *SURFACE_AGE_BANDS)
TOPOGRAPHY_BANDS = ("slope", "aspect", "distance_built_m")
TEMPORAL_HISTORY_BANDS = (
    "t2m_c",
    "rh2m",
    "precip_mm",
    "ndvi",
    "ndwi",
    "lst",
)
TEMPORAL_ATMOSPHERIC_BANDS = ("t2m_c", "rh2m", "precip_mm")
STAGE4_DIAGNOSTIC_COLUMNS = (
    "stage4_complete",
    "stage4_missing_bands",
    "stage4_missing_reason",
)


@dataclass(frozen=True)
class Stage1ExtractorConfig:
    samples_path: Path
    output_path: Path
    era5_collection: str
    bands: tuple[str, ...]
    chunk_size: int
    cloud_project: str
    feature_lag_days: int

    @classmethod
    def from_yaml(cls, root: Path, payload: dict) -> "Stage1ExtractorConfig":
        sampling = payload.get("sampling", {})
        stage1 = payload.get("stage1", {})
        modeling = payload.get("modeling", {})
        gee = payload.get("gee", {})
        samples_path = root / sampling.get(
            "samples_path", "data/interim/spatiotemporal_samples.parquet"
        )
        output_path = root / stage1.get(
            "output_path", "data/raw/gee/stage1/era5_land_samples.parquet"
        )
        return cls(
            samples_path=samples_path,
            output_path=output_path,
            era5_collection=str(
                stage1.get("era5_collection", "ECMWF/ERA5_LAND/DAILY_AGGR")
            ),
            bands=tuple(stage1.get("bands", list(DEFAULT_BANDS))),
            chunk_size=int(stage1.get("gee_sample_chunk_size", 5000)),
            cloud_project=str(gee.get("cloud_project", "")),
            feature_lag_days=int(modeling.get("feature_lag_days", 0)),
        )


@dataclass(frozen=True)
class Stage2ExtractorConfig:
    samples_path: Path
    output_path: Path
    ndvi_collection: str
    ndvi_band: str
    ndvi_scale_factor: float
    ndvi_lookback_days: int
    reflectance_fallback_days: int
    reflectance_collection: str
    ndwi_nir_band: str
    ndwi_swir_band: str
    reflectance_scale_factor: float
    lst_collection: str
    lst_band: str
    lst_scale_factor: float
    lst_fallback_days: int
    chunk_size: int
    cloud_project: str
    feature_lag_days: int

    @classmethod
    def from_yaml(cls, root: Path, payload: dict) -> "Stage2ExtractorConfig":
        sampling = payload.get("sampling", {})
        stage2 = payload.get("stage2", {})
        modeling = payload.get("modeling", {})
        gee = payload.get("gee", {})
        samples_path = root / sampling.get(
            "samples_path", "data/interim/spatiotemporal_samples.parquet"
        )
        output_path = root / stage2.get(
            "output_path", "data/raw/gee/stage2/surface_samples.parquet"
        )
        return cls(
            samples_path=samples_path,
            output_path=output_path,
            ndvi_collection=str(stage2.get("ndvi_collection", "MODIS/061/MOD13Q1")),
            ndvi_band=str(stage2.get("ndvi_band", "NDVI")),
            ndvi_scale_factor=float(stage2.get("ndvi_scale_factor", 0.0001)),
            ndvi_lookback_days=int(stage2.get("ndvi_lookback_days", 32)),
            reflectance_fallback_days=int(stage2.get("reflectance_fallback_days", 32)),
            reflectance_collection=str(
                stage2.get("reflectance_collection", "MODIS/061/MOD09GA")
            ),
            ndwi_nir_band=str(stage2.get("ndwi_nir_band", "sur_refl_b02")),
            ndwi_swir_band=str(stage2.get("ndwi_swir_band", "sur_refl_b06")),
            reflectance_scale_factor=float(
                stage2.get("reflectance_scale_factor", 0.0001)
            ),
            lst_collection=str(stage2.get("lst_collection", "MODIS/061/MOD11A1")),
            lst_band=str(stage2.get("lst_band", "LST_Day_1km")),
            lst_scale_factor=float(stage2.get("lst_scale_factor", 0.02)),
            lst_fallback_days=int(stage2.get("lst_fallback_days", 32)),
            chunk_size=int(stage2.get("gee_sample_chunk_size", 5000)),
            cloud_project=str(gee.get("cloud_project", "")),
            feature_lag_days=int(modeling.get("feature_lag_days", 0)),
        )


@dataclass(frozen=True)
class Stage3ExtractorConfig:
    samples_path: Path
    output_path: Path
    dem_image: str
    dem_band: str
    worldcover_image: str
    worldcover_band: str
    built_class_value: int
    built_distance_max_m: int
    built_distance_scale_m: int
    chunk_size: int
    scale_meters: int
    cloud_project: str

    @classmethod
    def from_yaml(cls, root: Path, payload: dict) -> "Stage3ExtractorConfig":
        sampling = payload.get("sampling", {})
        stage3 = payload.get("stage3", {})
        gee = payload.get("gee", {})
        samples_path = root / sampling.get(
            "samples_path", "data/interim/spatiotemporal_samples.parquet"
        )
        output_path = root / stage3.get(
            "output_path", "data/raw/gee/stage3/topography_samples.parquet"
        )
        return cls(
            samples_path=samples_path,
            output_path=output_path,
            dem_image=str(stage3.get("dem_image", "USGS/SRTMGL1_003")),
            dem_band=str(stage3.get("dem_band", "elevation")),
            worldcover_image=str(
                stage3.get("worldcover_image", "ESA/WorldCover/v200/2021")
            ),
            worldcover_band=str(stage3.get("worldcover_band", "Map")),
            built_class_value=int(stage3.get("built_class_value", 50)),
            built_distance_max_m=int(stage3.get("built_distance_max_m", 100000)),
            built_distance_scale_m=int(stage3.get("built_distance_scale_m", 100)),
            chunk_size=int(stage3.get("gee_sample_chunk_size", 5000)),
            scale_meters=int(stage3.get("gee_sample_scale_meters", 100)),
            cloud_project=str(gee.get("cloud_project", "")),
        )


@dataclass(frozen=True)
class Stage4ExtractorConfig:
    """Build settings for Stage 4 temporal history extraction."""

    samples_path: Path
    output_path: Path
    stage1: Stage1ExtractorConfig
    stage2: Stage2ExtractorConfig
    history_lookback_days: int
    include_current_day: bool
    chunk_size: int
    checkpoint_every_history_dates: int
    cloud_project: str
    feature_lag_days: int

    @classmethod
    def from_yaml(cls, root: Path, payload: dict) -> "Stage4ExtractorConfig":
        sampling = payload.get("sampling", {})
        stage4 = payload.get("stage4", {})
        ewma = payload.get("ewma", {})
        gee = payload.get("gee", {})
        samples_path = root / sampling.get(
            "samples_path", "data/interim/spatiotemporal_samples.parquet"
        )
        output_path = root / stage4.get(
            "history_output_path", "data/raw/gee/stage4/temporal_history.parquet"
        )
        stage1 = Stage1ExtractorConfig.from_yaml(root, payload)
        stage2 = Stage2ExtractorConfig.from_yaml(root, payload)
        half_lives = [int(v) for v in ewma.get("half_lives_days", [3, 7, 15])]
        default_lookback = max(60, max(half_lives) * 4 if half_lives else 60)
        return cls(
            samples_path=samples_path,
            output_path=output_path,
            stage1=stage1,
            stage2=stage2,
            history_lookback_days=int(ewma.get("lookback_days", default_lookback)),
            include_current_day=bool(ewma.get("include_current_day", False)),
            chunk_size=int(stage4.get("gee_sample_chunk_size", stage2.chunk_size)),
            checkpoint_every_history_dates=int(
                stage4.get("checkpoint_every_history_dates", 10)
            ),
            cloud_project=str(gee.get("cloud_project", "")),
            feature_lag_days=int(
                (payload.get("modeling", {}) or {}).get("feature_lag_days", 0)
            ),
        )


@dataclass(frozen=True)
class SourceSelection:
    """Selected image and diagnostics for one Stage 2 MODIS source."""

    source: str
    image: Any | None
    target_count: int
    window_count: int
    fallback_days: int | None
    selected_date: str | None
    window_start: str
    window_end: str
    pixel_fallback_days: int | None = None

    @property
    def found(self) -> bool:
        return self.image is not None

    @property
    def used_fallback(self) -> bool:
        return self.fallback_days is not None and self.fallback_days > 0


@dataclass(frozen=True)
class SurfaceImageResult:
    """Stage 2 composite image plus source-by-source diagnostics."""

    image: Any | None
    selections: dict[str, SourceSelection]
    band_images: dict[str, Any] = field(default_factory=dict)

    @property
    def missing_sources(self) -> list[str]:
        return [name for name, choice in self.selections.items() if not choice.found]

    @property
    def used_fallback(self) -> bool:
        return any(choice.used_fallback for choice in self.selections.values())


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "Makefile").exists() and (parent / "config" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _shard_path(base: Path, year: int) -> Path:
    return base.with_name(f"{base.stem}_{int(year)}{base.suffix}")


def _existing_year_shard(base: Path, year: int) -> pd.DataFrame | None:
    path = _shard_path(base, year)
    if path.exists():
        return pd.read_parquet(path)
    return None


def _complete_surface_ids(existing: pd.DataFrame | None) -> set[int]:
    """Return sample ids whose Stage 2 model surface bands are present."""
    if existing is None or existing.empty or "sample_id" not in existing.columns:
        return set()
    missing_cols = [col for col in SURFACE_BANDS if col not in existing.columns]
    if missing_cols:
        return set()
    complete = existing.dropna(subset=list(SURFACE_BANDS))
    return set(int(v) for v in complete["sample_id"].tolist())


def _complete_topography_ids(existing: pd.DataFrame | None) -> set[int]:
    """Return sample ids whose Stage 3 static spatial bands are present."""
    if existing is None or existing.empty or "sample_id" not in existing.columns:
        return set()
    missing_cols = [col for col in TOPOGRAPHY_BANDS if col not in existing.columns]
    if missing_cols:
        return set()
    complete = existing.dropna(subset=list(TOPOGRAPHY_BANDS))
    return set(int(v) for v in complete["sample_id"].tolist())


def _drop_sample_ids(
    existing: pd.DataFrame | None, sample_ids: set[int]
) -> pd.DataFrame | None:
    """Drop stale rows that will be retried in this run."""
    if existing is None or existing.empty or not sample_ids:
        return existing
    return existing[~existing["sample_id"].astype(int).isin(sample_ids)].reset_index(
        drop=True
    )


def _sample_one_day(
    image,
    lon: np.ndarray,
    lat: np.ndarray,
    sample_ids: np.ndarray,
    bands: tuple[str, ...],
    chunk_size: int,
    scale_meters: int = 1000,
) -> pd.DataFrame:
    """Server-side sampleRegions over one day's points, chunked."""
    import ee

    rows: list[dict] = []
    for start in range(0, len(sample_ids), chunk_size):
        end = min(start + chunk_size, len(sample_ids))
        features = [
            ee.Feature(
                ee.Geometry.Point([float(lon[i]), float(lat[i])]),
                {"_sample_id": int(sample_ids[i])},
            )
            for i in range(start, end)
        ]
        fc = ee.FeatureCollection(features)
        sampled = image.select(list(bands)).sampleRegions(
            collection=fc,
            properties=["_sample_id"],
            scale=int(scale_meters),
            projection="EPSG:4326",
            tileScale=4,
        )
        payload = sampled.getInfo()
        for feat in payload.get("features", []):
            props = feat.get("properties", {}) or {}
            row = {"sample_id": int(props.get("_sample_id", -1))}
            for band in bands:
                row[band] = props.get(band)
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["sample_id", *bands])
    return pd.DataFrame(rows)


def _topography_image(ee_module, cfg: Stage3ExtractorConfig):
    """Build the static Stage 3 slope, aspect, and built-up distance image."""
    dem = ee_module.Image(cfg.dem_image).select(cfg.dem_band)
    terrain = ee_module.Terrain.products(dem)
    slope = terrain.select("slope").toFloat().rename("slope")
    aspect = terrain.select("aspect").toFloat().rename("aspect")

    worldcover = ee_module.Image(cfg.worldcover_image).select(cfg.worldcover_band)
    built = (
        worldcover.eq(int(cfg.built_class_value))
        .unmask(0)
        .reproject(crs=worldcover.projection(), scale=int(cfg.built_distance_scale_m))
    )
    max_pixels = max(
        1, int(np.ceil(cfg.built_distance_max_m / cfg.built_distance_scale_m))
    )
    distance_built = (
        built.fastDistanceTransform(max_pixels)
        .sqrt()
        .multiply(float(cfg.built_distance_scale_m))
        .toFloat()
        .rename("distance_built_m")
    )
    return slope.addBands(aspect).addBands(distance_built)


def _topography_sample_coverage(
    sampled: pd.DataFrame, expected_sample_ids: np.ndarray
) -> dict[str, object]:
    """Summarize complete and missing Stage 3 sample coverage."""
    expected = pd.DataFrame({"sample_id": [int(v) for v in expected_sample_ids]})
    if sampled.empty:
        merged = expected.copy()
        for band in TOPOGRAPHY_BANDS:
            merged[band] = np.nan
    else:
        cols = ["sample_id", *TOPOGRAPHY_BANDS]
        merged = expected.merge(sampled[cols], on="sample_id", how="left")
    complete_mask = merged[list(TOPOGRAPHY_BANDS)].notna().all(axis=1)
    missing_by_source = {
        band: int(merged[band].isna().sum()) for band in TOPOGRAPHY_BANDS
    }
    return {
        "expected": int(len(expected)),
        "rows_returned": int(merged[list(TOPOGRAPHY_BANDS)].notna().any(axis=1).sum()),
        "complete": int(complete_mask.sum()),
        "missing_any": int((~complete_mask).sum()),
        "missing_by_source": missing_by_source,
    }


def _ee_count(collection) -> int:
    return int(collection.size().getInfo())


def _ee_image_date(image) -> str | None:
    """Return an EE image's system date as YYYY-MM-DD when available."""
    if image is None:
        return None
    try:
        millis = image.get("system:time_start").getInfo()
    except Exception:
        return None
    if millis is None:
        return None
    return pd.to_datetime(int(millis), unit="ms", utc=True).strftime("%Y-%m-%d")


def _select_recent_image(
    ee_module,
    *,
    source: str,
    collection_name: str,
    day_ts: pd.Timestamp,
    lookback_days: int,
) -> SourceSelection:
    """Select the most recent image at or before the target day within a window."""
    day_str = day_ts.strftime("%Y-%m-%d")
    next_str = (day_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    window_start_ts = day_ts - pd.Timedelta(days=int(lookback_days))
    window_start = window_start_ts.strftime("%Y-%m-%d")

    target_collection = ee_module.ImageCollection(collection_name).filterDate(
        day_str, next_str
    )
    window_collection = (
        ee_module.ImageCollection(collection_name)
        .filterDate(window_start, next_str)
        .sort("system:time_start", False)
    )
    target_count = _ee_count(target_collection)
    window_count = _ee_count(window_collection)
    if window_count == 0:
        return SourceSelection(
            source=source,
            image=None,
            target_count=target_count,
            window_count=window_count,
            fallback_days=None,
            selected_date=None,
            window_start=window_start,
            window_end=next_str,
        )

    image = ee_module.Image(window_collection.first())
    selected_date = _ee_image_date(image)
    fallback_days = None
    if selected_date is not None:
        fallback_days = int((day_ts - pd.Timestamp(selected_date)).days)
    return SourceSelection(
        source=source,
        image=image,
        target_count=target_count,
        window_count=window_count,
        fallback_days=fallback_days,
        selected_date=selected_date,
        window_start=window_start,
        window_end=next_str,
    )


def _pixel_age_bands(
    ee_module,
    *,
    value_image,
    image,
    day_ee,
    value_band: str,
    age_band: str,
):
    """Attach age and recency bands to one valid-value image."""
    age_days = (
        ee_module.Image.constant(
            day_ee.difference(ee_module.Date(image.get("system:time_start")), "day")
        )
        .toFloat()
        .rename(age_band)
        .updateMask(value_image.mask())
    )
    recency = (
        ee_module.Image.constant(
            ee_module.Date(image.get("system:time_start")).millis()
        )
        .toDouble()
        .rename("recency_millis")
        .updateMask(value_image.mask())
    )
    return value_image.rename(value_band).addBands(age_days).addBands(recency)


def _pixel_mosaic_selection(
    ee_module,
    *,
    source: str,
    collection_name: str,
    day_ts: pd.Timestamp,
    lookback_days: int,
    build_value_image,
) -> SourceSelection:
    """Build a pixel-wise recent-valid surface mosaic over the fallback window."""
    day_str = day_ts.strftime("%Y-%m-%d")
    next_str = (day_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    window_start = (day_ts - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    target_collection = ee_module.ImageCollection(collection_name).filterDate(
        day_str, next_str
    )
    window_collection = (
        ee_module.ImageCollection(collection_name)
        .filterDate(window_start, next_str)
        .sort("system:time_start", False)
    )
    target_count = _ee_count(target_collection)
    window_count = _ee_count(window_collection)
    if window_count == 0:
        return SourceSelection(
            source=source,
            image=None,
            target_count=target_count,
            window_count=window_count,
            fallback_days=None,
            selected_date=None,
            window_start=window_start,
            window_end=next_str,
            pixel_fallback_days=lookback_days,
        )

    day_ee = ee_module.Date(day_str)
    value_band = source
    age_band = f"{source}_age_days"

    def add_value_bands(image):
        image = ee_module.Image(image)
        value_image = build_value_image(image)
        return _pixel_age_bands(
            ee_module,
            value_image=value_image,
            image=image,
            day_ee=day_ee,
            value_band=value_band,
            age_band=age_band,
        )

    mosaic = (
        window_collection.map(add_value_bands)
        .qualityMosaic("recency_millis")
        .select([value_band, age_band])
    )
    first_image = ee_module.Image(window_collection.first())
    selected_date = _ee_image_date(first_image)
    fallback_days = None
    if selected_date is not None:
        fallback_days = int((day_ts - pd.Timestamp(selected_date)).days)
    return SourceSelection(
        source=source,
        image=mosaic,
        target_count=target_count,
        window_count=window_count,
        fallback_days=fallback_days,
        selected_date=selected_date,
        window_start=window_start,
        window_end=next_str,
        pixel_fallback_days=lookback_days,
    )


def _select_ndvi_pixel_fallback_image(
    ee_module,
    *,
    cfg: Stage2ExtractorConfig,
    day_ts: pd.Timestamp,
) -> SourceSelection:
    """Build a pixel-wise recent-valid NDVI mosaic over the fallback window."""
    return _pixel_mosaic_selection(
        ee_module,
        source="ndvi",
        collection_name=cfg.ndvi_collection,
        day_ts=day_ts,
        lookback_days=cfg.ndvi_lookback_days,
        build_value_image=lambda image: image.select(cfg.ndvi_band).multiply(
            cfg.ndvi_scale_factor
        ),
    )


def _select_ndwi_pixel_fallback_image(
    ee_module,
    *,
    cfg: Stage2ExtractorConfig,
    day_ts: pd.Timestamp,
) -> SourceSelection:
    """Build a pixel-wise recent-valid NDWI mosaic over the fallback window."""

    def build_ndwi(image):
        return image.expression(
            "(nir - swir) / (nir + swir)",
            {
                "nir": image.select(cfg.ndwi_nir_band).multiply(
                    cfg.reflectance_scale_factor
                ),
                "swir": image.select(cfg.ndwi_swir_band).multiply(
                    cfg.reflectance_scale_factor
                ),
            },
        )

    return _pixel_mosaic_selection(
        ee_module,
        source="ndwi",
        collection_name=cfg.reflectance_collection,
        day_ts=day_ts,
        lookback_days=cfg.reflectance_fallback_days,
        build_value_image=build_ndwi,
    )


def _select_lst_pixel_fallback_image(
    ee_module,
    *,
    cfg: Stage2ExtractorConfig,
    day_ts: pd.Timestamp,
) -> SourceSelection:
    """Build a pixel-wise recent-valid LST mosaic over the fallback window."""
    return _pixel_mosaic_selection(
        ee_module,
        source="lst",
        collection_name=cfg.lst_collection,
        day_ts=day_ts,
        lookback_days=cfg.lst_fallback_days,
        build_value_image=lambda image: image.select(cfg.lst_band).multiply(
            cfg.lst_scale_factor
        ),
    )


def _modis_surface_image(day_ts: pd.Timestamp, cfg: Stage2ExtractorConfig):
    """Build a MODIS surface image with independent temporal fallback per source."""
    import ee

    selections = {
        "ndvi": _select_ndvi_pixel_fallback_image(
            ee,
            cfg=cfg,
            day_ts=day_ts,
        ),
        "ndwi": _select_ndwi_pixel_fallback_image(
            ee,
            cfg=cfg,
            day_ts=day_ts,
        ),
        "lst": _select_lst_pixel_fallback_image(
            ee,
            cfg=cfg,
            day_ts=day_ts,
        ),
    }

    result = SurfaceImageResult(image=None, selections=selections)
    if result.missing_sources:
        logger.warning(
            "stage2 date=%s missing final MODIS source(s) after fallback: %s",
            day_ts.strftime("%Y-%m-%d"),
            result.missing_sources,
        )
        return result

    ndvi = selections["ndvi"].image
    ndwi = selections["ndwi"].image
    lst = selections["lst"].image
    band_images = {"ndvi": ndvi, "ndwi": ndwi, "lst": lst}
    return SurfaceImageResult(
        image=ndvi.addBands(ndwi).addBands(lst.select("lst")),
        selections=selections,
        band_images=band_images,
    )


def _surface_selection_summary(
    result: SurfaceImageResult,
) -> dict[str, dict[str, object]]:
    """Compact diagnostics suitable for logs and tests."""
    return {
        name: {
            "target_count": choice.target_count,
            "window_count": choice.window_count,
            "fallback_days": choice.fallback_days,
            "selected_date": choice.selected_date,
            "window_start": choice.window_start,
            "window_end": choice.window_end,
            "pixel_fallback_days": choice.pixel_fallback_days,
        }
        for name, choice in result.selections.items()
    }


def _surface_sample_coverage(
    sampled: pd.DataFrame, expected_sample_ids: np.ndarray
) -> dict[str, object]:
    """Summarize complete and missing Stage 2 sample coverage for one day."""
    expected = pd.DataFrame({"sample_id": [int(v) for v in expected_sample_ids]})
    if sampled.empty:
        merged = expected.copy()
        for band in SURFACE_BANDS:
            merged[band] = np.nan
    else:
        cols = ["sample_id", *SURFACE_BANDS]
        cols.extend([band for band in SURFACE_AGE_BANDS if band in sampled.columns])
        merged = expected.merge(sampled[cols], on="sample_id", how="left")
    complete_mask = merged[list(SURFACE_BANDS)].notna().all(axis=1)
    any_band_mask = merged[list(SURFACE_BANDS)].notna().any(axis=1)
    missing_by_source = {band: int(merged[band].isna().sum()) for band in SURFACE_BANDS}
    coverage = {
        "expected": int(len(expected)),
        "rows_returned": int(any_band_mask.sum()),
        "complete": int(complete_mask.sum()),
        "missing_any": int((~complete_mask).sum()),
        "missing_by_source": missing_by_source,
    }
    for band in SURFACE_BANDS:
        age_col = f"{band}_age_days"
        if age_col not in merged.columns:
            continue
        band_valid = merged[band].notna()
        ages = pd.to_numeric(merged.loc[band_valid, age_col], errors="coerce")
        ages_with_values = ages.dropna()
        fallback_ages = ages_with_values[ages_with_values > 0]
        coverage[age_col] = {
            "valid": int(len(ages_with_values)),
            "target_day": int((ages_with_values == 0).sum()),
            "fallback": int(len(fallback_ages)),
            "max": None if ages_with_values.empty else int(ages_with_values.max()),
            "mean": None if ages_with_values.empty else float(ages_with_values.mean()),
        }
    return coverage


def _annotate_stage4_history_gaps(history: pd.DataFrame) -> pd.DataFrame:
    """Attach explicit missing-source diagnostics to Stage 4 history rows."""
    out = history.copy()
    missing_matrix = out[list(TEMPORAL_HISTORY_BANDS)].isna()
    out["stage4_complete"] = ~missing_matrix.any(axis=1)

    missing_bands: list[str | None] = []
    missing_reasons: list[str | None] = []
    for _, row in missing_matrix.iterrows():
        bands = [band for band, is_missing in row.items() if bool(is_missing)]
        if not bands:
            missing_bands.append(None)
            missing_reasons.append(None)
            continue
        missing_bands.append(",".join(bands))
        atmospheric_missing = [
            band for band in bands if band in TEMPORAL_ATMOSPHERIC_BANDS
        ]
        surface_missing = [band for band in bands if band in SURFACE_BANDS]
        reasons = []
        if atmospheric_missing:
            reasons.append("era5_sample_missing")
        if surface_missing:
            reasons.append("surface_pixel_missing_after_fallback")
        missing_reasons.append(";".join(reasons) if reasons else "unknown")

    out["stage4_missing_bands"] = missing_bands
    out["stage4_missing_reason"] = missing_reasons
    return out


def _stage4_history_sample_coverage(sampled: pd.DataFrame) -> dict[str, object]:
    """Summarize one Stage 4 history-date sample for logs."""
    complete_mask = sampled[list(TEMPORAL_HISTORY_BANDS)].notna().all(axis=1)
    coverage: dict[str, object] = {
        "expected": int(len(sampled)),
        "complete": int(complete_mask.sum()),
        "missing_any": int((~complete_mask).sum()),
        "missing_by_source": {
            band: int(sampled[band].isna().sum()) for band in TEMPORAL_HISTORY_BANDS
        },
    }
    if "stage4_missing_reason" in sampled:
        reason_counts = (
            sampled["stage4_missing_reason"].dropna().value_counts().to_dict()
        )
        coverage["missing_reason_counts"] = {
            str(key): int(value) for key, value in reason_counts.items()
        }
    for band in SURFACE_BANDS:
        age_col = f"{band}_age_days"
        if age_col not in sampled.columns:
            continue
        band_valid = sampled[band].notna()
        ages = pd.to_numeric(sampled.loc[band_valid, age_col], errors="coerce")
        ages_with_values = ages.dropna()
        fallback_ages = ages_with_values[ages_with_values > 0]
        coverage[age_col] = {
            "valid": int(len(ages_with_values)),
            "target_day": int((ages_with_values == 0).sum()),
            "fallback": int(len(fallback_ages)),
            "max": None if ages_with_values.empty else int(ages_with_values.max()),
            "mean": None if ages_with_values.empty else float(ages_with_values.mean()),
        }
    return coverage


def _active_log_files() -> list[str]:
    """Return file handlers attached to this logger for startup diagnostics."""
    paths = []
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            paths.append(str(Path(handler.baseFilename).resolve()))
    return paths


def _log_file_status() -> None:
    """Log whether the extractor has an active file logger."""
    disabled = os.environ.get("CERRADO_DISABLE_FILE_LOG", "0") == "1"
    logger.info(
        "logging status file_logging_disabled=%s active_log_files=%s",
        disabled,
        _active_log_files(),
    )


def _log_stage2_day(
    *,
    day_ts: pd.Timestamp,
    sample_count: int,
    result: SurfaceImageResult,
    coverage: dict[str, object] | None = None,
) -> None:
    """Emit one descriptive Stage 2 extraction log line for a target day."""
    logger.info(
        "stage2 date=%s samples=%d source_selection=%s coverage=%s",
        day_ts.strftime("%Y-%m-%d"),
        sample_count,
        _surface_selection_summary(result),
        coverage,
    )


def _sample_surface_bands_independently(
    result: SurfaceImageResult,
    lon: np.ndarray,
    lat: np.ndarray,
    sample_ids: np.ndarray,
    chunk_size: int,
) -> pd.DataFrame:
    """Sample Stage 2 bands one at a time so masks do not erase whole rows."""
    out = pd.DataFrame({"sample_id": [int(v) for v in sample_ids]})
    for band in SURFACE_BANDS:
        image = result.band_images[band]
        request_bands = (band, f"{band}_age_days")
        sampled = _sample_one_day(
            image,
            lon,
            lat,
            sample_ids,
            bands=request_bands,
            chunk_size=chunk_size,
        )
        for col in request_bands:
            if col not in sampled.columns:
                sampled[col] = np.nan
        out = out.merge(
            sampled[["sample_id", *request_bands]], on="sample_id", how="left"
        )
    return out


def _era5_image_for_day(day_ts: pd.Timestamp, cfg: Stage1ExtractorConfig):
    """Return the ERA5-Land image for one day, or None when unavailable."""
    import ee

    day_str = day_ts.strftime("%Y-%m-%d")
    next_str = (day_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    image_collection = ee.ImageCollection(cfg.era5_collection).filterDate(
        day_str, next_str
    )
    count = image_collection.size().getInfo()
    if count == 0:
        return None
    return ee.Image(image_collection.first())


def _derive_history_atmospheric_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Derive scalar atmospheric Stage 4 history variables from raw ERA5 bands."""
    out = raw[["sample_id"]].copy()
    t2m_c = raw["temperature_2m"].astype(float) - 273.15
    td_c = raw["dewpoint_temperature_2m"].astype(float) - 273.15
    es_t = 6.112 * np.exp(17.67 * t2m_c.to_numpy() / (t2m_c.to_numpy() + 243.5))
    es_td = 6.112 * np.exp(17.67 * td_c.to_numpy() / (td_c.to_numpy() + 243.5))
    out["t2m_c"] = t2m_c
    out["rh2m"] = np.clip(100.0 * es_td / es_t, 0.0, 100.0)
    out["precip_mm"] = raw["total_precipitation_sum"].astype(float) * 1000.0
    return out


def _history_request_rows(
    samples: pd.DataFrame, *, lookback_days: int, include_current_day: bool
) -> pd.DataFrame:
    """Expand target rows into one row per requested historical lag day."""
    start_lag = 0 if include_current_day else 1
    lags = np.arange(start_lag, int(lookback_days) + 1, dtype=np.int16)
    if len(lags) == 0:
        raise ValueError("Stage 4 history needs at least one lag day.")
    repeated = samples.loc[samples.index.repeat(len(lags))].copy()
    repeated["lag_days"] = np.tile(lags, len(samples))
    repeated["history_date"] = repeated["covariate_date"] - pd.to_timedelta(
        repeated["lag_days"].astype(int), unit="D"
    )
    return repeated


def _complete_history_keys(existing: pd.DataFrame | None) -> set[tuple[int, int]]:
    """Return `(sample_id, lag_days)` keys with complete Stage 4 history features."""
    if existing is None or existing.empty:
        return set()
    if "sample_id" not in existing.columns or "lag_days" not in existing.columns:
        return set()
    missing_cols = [
        col for col in TEMPORAL_HISTORY_BANDS if col not in existing.columns
    ]
    if missing_cols:
        return set()
    complete = existing.dropna(subset=list(TEMPORAL_HISTORY_BANDS))
    return set(
        zip(
            complete["sample_id"].astype(int).tolist(),
            complete["lag_days"].astype(int).tolist(),
            strict=False,
        )
    )


def _resolved_history_keys(existing: pd.DataFrame | None) -> set[tuple[int, int]]:
    """Return Stage 4 history keys that should not be retried.

    Fully complete history rows are resolved. Rows with complete atmospheric
    values plus explicit Stage 4 missing diagnostics are also resolved because
    sparse MODIS pixel masks are deterministic after the configured fallback
    window and EWMA can ignore those unavailable source observations.
    """
    if existing is None or existing.empty:
        return set()
    if "sample_id" not in existing.columns or "lag_days" not in existing.columns:
        return set()
    missing_cols = [col for col in TEMPORAL_HISTORY_BANDS if col not in existing]
    if missing_cols:
        return set()

    complete_mask = existing[list(TEMPORAL_HISTORY_BANDS)].notna().all(axis=1)
    resolved_mask = complete_mask.copy()
    has_diagnostics = all(col in existing.columns for col in STAGE4_DIAGNOSTIC_COLUMNS)
    if has_diagnostics:
        diagnosed_missing = existing["stage4_missing_reason"].notna()
        resolved_mask = resolved_mask | diagnosed_missing

    resolved = existing.loc[resolved_mask]
    return set(
        zip(
            resolved["sample_id"].astype(int).tolist(),
            resolved["lag_days"].astype(int).tolist(),
            strict=False,
        )
    )


def _drop_history_keys(
    existing: pd.DataFrame | None, keys: set[tuple[int, int]]
) -> pd.DataFrame | None:
    """Drop stale Stage 4 history rows that will be retried."""
    if existing is None or existing.empty or not keys:
        return existing
    key_series = list(
        zip(
            existing["sample_id"].astype(int).tolist(),
            existing["lag_days"].astype(int).tolist(),
            strict=False,
        )
    )
    keep = [key not in keys for key in key_series]
    return existing.loc[keep].reset_index(drop=True)


def _write_stage4_year_checkpoint(
    *,
    year_path: Path,
    existing: pd.DataFrame | None,
    buffered_rows: list[pd.DataFrame],
    total_requests: int,
    year: int,
    reason: str,
) -> pd.DataFrame | None:
    """Merge buffered Stage 4 history rows into the yearly shard and write it."""
    if not buffered_rows:
        return existing
    appended = pd.concat(buffered_rows, ignore_index=True)
    retry_keys = set(
        zip(
            appended["sample_id"].astype(int).tolist(),
            appended["lag_days"].astype(int).tolist(),
            strict=False,
        )
    )
    existing_for_merge = _drop_history_keys(existing, retry_keys)
    merged = (
        pd.concat([existing_for_merge, appended], ignore_index=True)
        if existing_for_merge is not None
        else appended
    )
    merged = merged.drop_duplicates(
        subset=["sample_id", "lag_days"], keep="last"
    ).reset_index(drop=True)
    merged.to_parquet(year_path, index=False)
    complete_after = _complete_history_keys(merged)
    resolved_after = _resolved_history_keys(merged)
    coverage_pct = 100.0 * len(complete_after) / int(total_requests)
    resolved_pct = 100.0 * len(resolved_after) / int(total_requests)
    logger.info(
        "stage4 year=%d checkpoint=%s wrote %s "
        "(rows=%d; complete_history=%d/%d %.2f%%; "
        "resolved_history=%d/%d %.2f%%; buffered_rows=%d)",
        year,
        reason,
        year_path,
        len(merged),
        len(complete_after),
        int(total_requests),
        coverage_pct,
        len(resolved_after),
        int(total_requests),
        resolved_pct,
        len(appended),
    )
    return merged


def extract_stage1(cfg: Stage1ExtractorConfig) -> Path:
    """Run Stage 1 ERA5-Land extraction over the configured samples parquet."""
    if not cfg.samples_path.exists():
        raise FileNotFoundError(
            f"Missing samples parquet: {cfg.samples_path}. Run sample-absences first."
        )
    import ee

    if cfg.cloud_project:
        ee.Initialize(project=cfg.cloud_project)
    else:
        ee.Initialize()

    samples = pd.read_parquet(cfg.samples_path).reset_index(drop=True)
    samples["sample_id"] = np.arange(len(samples), dtype=np.int64)
    samples["date"] = pd.to_datetime(samples["date"]).dt.normalize()
    samples["covariate_date"] = samples["date"] - pd.to_timedelta(
        int(cfg.feature_lag_days), unit="D"
    )

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    years = sorted(samples["covariate_date"].dt.year.unique().tolist())

    for year in years:
        year_path = _shard_path(cfg.output_path, int(year))
        year_samples = samples[samples["covariate_date"].dt.year == int(year)]
        if year_samples.empty:
            continue
        existing = _existing_year_shard(cfg.output_path, int(year))
        existing_ids = (
            set(int(v) for v in existing["sample_id"].tolist())
            if existing is not None
            else set()
        )
        pending = year_samples[~year_samples["sample_id"].isin(existing_ids)]
        if pending.empty:
            logger.info("year=%d already complete (%s)", year, year_path)
            continue
        logger.info(
            "year=%d pending=%d / total=%d",
            year,
            len(pending),
            len(year_samples),
        )

        new_rows: list[pd.DataFrame] = []
        unique_dates = sorted(pending["covariate_date"].unique())
        for i, day in enumerate(unique_dates, start=1):
            day_ts = pd.Timestamp(day)
            day_pending = pending[pending["covariate_date"] == day_ts]
            day_str = day_ts.strftime("%Y-%m-%d")
            next_str = (day_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            image_collection = ee.ImageCollection(cfg.era5_collection).filterDate(
                day_str, next_str
            )
            count = image_collection.size().getInfo()
            if count == 0:
                logger.warning(
                    "no ERA5 image for date=%s; skipping %d points",
                    day_str,
                    len(day_pending),
                )
                continue
            image = ee.Image(image_collection.first())
            df = _sample_one_day(
                image,
                day_pending["lon"].to_numpy(),
                day_pending["lat"].to_numpy(),
                day_pending["sample_id"].to_numpy(),
                bands=cfg.bands,
                chunk_size=cfg.chunk_size,
            )
            df["covariate_date"] = day_ts
            new_rows.append(df)
            if i % 25 == 0:
                logger.info("year=%d progress=%d/%d days", year, i, len(unique_dates))

        if not new_rows:
            continue
        appended = pd.concat(new_rows, ignore_index=True)
        merged = (
            pd.concat([existing, appended], ignore_index=True)
            if existing is not None
            else appended
        )
        merged = merged.drop_duplicates(subset=["sample_id"], keep="last").reset_index(
            drop=True
        )
        merged.to_parquet(year_path, index=False)
        logger.info("wrote %s (rows=%d)", year_path, len(merged))

    # Combine shards into one canonical parquet.
    shards = [
        _shard_path(cfg.output_path, int(y))
        for y in years
        if _shard_path(cfg.output_path, int(y)).exists()
    ]
    if shards:
        combined = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
        combined.to_parquet(cfg.output_path, index=False)
        logger.info(
            "wrote %s (rows=%d) combined from %d shards",
            cfg.output_path,
            len(combined),
            len(shards),
        )
    return cfg.output_path


def extract_stage2(cfg: Stage2ExtractorConfig) -> Path:
    """Run Stage 2 MODIS surface extraction over the configured samples parquet."""
    _log_file_status()
    if not cfg.samples_path.exists():
        raise FileNotFoundError(
            f"Missing samples parquet: {cfg.samples_path}. Run sample-absences first."
        )
    import ee

    if cfg.cloud_project:
        ee.Initialize(project=cfg.cloud_project)
    else:
        ee.Initialize()

    samples = pd.read_parquet(cfg.samples_path).reset_index(drop=True)
    samples["sample_id"] = np.arange(len(samples), dtype=np.int64)
    samples["date"] = pd.to_datetime(samples["date"]).dt.normalize()
    samples["covariate_date"] = samples["date"] - pd.to_timedelta(
        int(cfg.feature_lag_days), unit="D"
    )

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    years = sorted(samples["covariate_date"].dt.year.unique().tolist())

    for year in years:
        year_path = _shard_path(cfg.output_path, int(year))
        year_samples = samples[samples["covariate_date"].dt.year == int(year)]
        if year_samples.empty:
            continue
        existing = _existing_year_shard(cfg.output_path, int(year))
        complete_existing_ids = _complete_surface_ids(existing)
        pending = year_samples[~year_samples["sample_id"].isin(complete_existing_ids)]
        if pending.empty:
            logger.info("year=%d already complete (%s)", year, year_path)
            continue
        logger.info(
            "stage2 year=%d pending=%d / total=%d",
            year,
            len(pending),
            len(year_samples),
        )

        new_rows: list[pd.DataFrame] = []
        unique_dates = sorted(pending["covariate_date"].unique())
        year_stats = {
            "days_complete_on_target": 0,
            "days_with_fallback": 0,
            "days_failed_final": 0,
            "samples_requested": int(len(pending)),
            "samples_complete": 0,
        }
        for i, day in enumerate(unique_dates, start=1):
            day_ts = pd.Timestamp(day)
            day_pending = pending[pending["covariate_date"] == day_ts]
            result = _modis_surface_image(day_ts, cfg)
            if result.image is None:
                year_stats["days_failed_final"] += 1
                _log_stage2_day(
                    day_ts=day_ts,
                    sample_count=len(day_pending),
                    result=result,
                    coverage=None,
                )
                continue
            if all(
                choice.target_count > 0 and not choice.used_fallback
                for choice in result.selections.values()
            ):
                year_stats["days_complete_on_target"] += 1
            elif result.used_fallback:
                year_stats["days_with_fallback"] += 1
            df = _sample_surface_bands_independently(
                result,
                day_pending["lon"].to_numpy(),
                day_pending["lat"].to_numpy(),
                day_pending["sample_id"].to_numpy(),
                chunk_size=cfg.chunk_size,
            )
            df["covariate_date"] = day_ts
            coverage = _surface_sample_coverage(
                df,
                day_pending["sample_id"].to_numpy(),
            )
            year_stats["samples_complete"] += int(coverage["complete"])
            _log_stage2_day(
                day_ts=day_ts,
                sample_count=len(day_pending),
                result=result,
                coverage=coverage,
            )
            new_rows.append(df)
            if i % 25 == 0:
                logger.info(
                    "stage2 year=%d progress=%d/%d days", year, i, len(unique_dates)
                )

        if not new_rows:
            complete_ids_after = _complete_surface_ids(existing)
            coverage_pct = 100.0 * len(complete_ids_after) / len(year_samples)
            logger.info(
                "stage2 year=%d summary=%s final_complete=%d/%d (%.2f%%)",
                year,
                year_stats,
                len(complete_ids_after),
                len(year_samples),
                coverage_pct,
            )
            continue
        appended = pd.concat(new_rows, ignore_index=True)
        retry_ids = set(int(v) for v in pending["sample_id"].tolist())
        existing_for_merge = _drop_sample_ids(existing, retry_ids)
        merged = (
            pd.concat([existing_for_merge, appended], ignore_index=True)
            if existing_for_merge is not None
            else appended
        )
        merged = merged.drop_duplicates(subset=["sample_id"], keep="last").reset_index(
            drop=True
        )
        merged.to_parquet(year_path, index=False)
        complete_ids_after = _complete_surface_ids(merged)
        coverage_pct = 100.0 * len(complete_ids_after) / len(year_samples)
        logger.info(
            "stage2 year=%d summary=%s final_complete=%d/%d (%.2f%%)",
            year,
            year_stats,
            len(complete_ids_after),
            len(year_samples),
            coverage_pct,
        )
        logger.info("wrote %s (rows=%d)", year_path, len(merged))

    shards = [
        _shard_path(cfg.output_path, int(y))
        for y in years
        if _shard_path(cfg.output_path, int(y)).exists()
    ]
    if shards:
        combined = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
        combined.to_parquet(cfg.output_path, index=False)
        logger.info(
            "wrote %s (rows=%d) combined from %d shards",
            cfg.output_path,
            len(combined),
            len(shards),
        )
    return cfg.output_path


def extract_stage3(cfg: Stage3ExtractorConfig) -> Path:
    """Run Stage 3 static spatial extraction over the configured samples parquet."""
    _log_file_status()
    if not cfg.samples_path.exists():
        raise FileNotFoundError(
            f"Missing samples parquet: {cfg.samples_path}. Run sample-absences first."
        )
    import ee

    if cfg.cloud_project:
        ee.Initialize(project=cfg.cloud_project)
    else:
        ee.Initialize()

    samples = pd.read_parquet(cfg.samples_path).reset_index(drop=True)
    samples["sample_id"] = np.arange(len(samples), dtype=np.int64)

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_parquet(cfg.output_path) if cfg.output_path.exists() else None
    complete_existing_ids = _complete_topography_ids(existing)
    pending = samples[~samples["sample_id"].isin(complete_existing_ids)]
    if pending.empty:
        logger.info("stage3 already complete (%s)", cfg.output_path)
        return cfg.output_path

    logger.info(
        "stage3 pending=%d / total=%d bands=%s",
        len(pending),
        len(samples),
        TOPOGRAPHY_BANDS,
    )

    image = _topography_image(ee, cfg)
    appended = _sample_one_day(
        image,
        pending["lon"].to_numpy(),
        pending["lat"].to_numpy(),
        pending["sample_id"].to_numpy(),
        bands=TOPOGRAPHY_BANDS,
        chunk_size=cfg.chunk_size,
        scale_meters=cfg.scale_meters,
    )
    coverage = _topography_sample_coverage(
        appended,
        pending["sample_id"].to_numpy(),
    )
    logger.info("stage3 coverage=%s", coverage)

    retry_ids = set(int(v) for v in pending["sample_id"].tolist())
    existing_for_merge = _drop_sample_ids(existing, retry_ids)
    merged = (
        pd.concat([existing_for_merge, appended], ignore_index=True)
        if existing_for_merge is not None
        else appended
    )
    merged = merged.drop_duplicates(subset=["sample_id"], keep="last").reset_index(
        drop=True
    )
    merged.to_parquet(cfg.output_path, index=False)
    complete_ids_after = _complete_topography_ids(merged)
    coverage_pct = 100.0 * len(complete_ids_after) / len(samples)
    logger.info(
        "wrote %s (rows=%d; final_complete=%d/%d %.2f%%)",
        cfg.output_path,
        len(merged),
        len(complete_ids_after),
        len(samples),
        coverage_pct,
    )
    return cfg.output_path


def extract_stage4(cfg: Stage4ExtractorConfig) -> Path:
    """Run Stage 4 temporal history extraction over configured sample points."""
    _log_file_status()
    if not cfg.samples_path.exists():
        raise FileNotFoundError(
            f"Missing samples parquet: {cfg.samples_path}. Run sample-absences first."
        )
    import ee

    if cfg.cloud_project:
        ee.Initialize(project=cfg.cloud_project)
    else:
        ee.Initialize()

    samples = pd.read_parquet(cfg.samples_path).reset_index(drop=True)
    samples["sample_id"] = np.arange(len(samples), dtype=np.int64)
    samples["date"] = pd.to_datetime(samples["date"]).dt.normalize()
    samples["covariate_date"] = samples["date"] - pd.to_timedelta(
        int(cfg.feature_lag_days), unit="D"
    )

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    target_years = sorted(samples["covariate_date"].dt.year.unique().tolist())
    logger.info(
        "stage4 temporal history extraction lookback_days=%d "
        "include_current_day=%s checkpoint_every_history_dates=%d",
        cfg.history_lookback_days,
        cfg.include_current_day,
        cfg.checkpoint_every_history_dates,
    )

    for year in target_years:
        year_path = _shard_path(cfg.output_path, int(year))
        year_samples = samples[samples["covariate_date"].dt.year == int(year)]
        if year_samples.empty:
            continue
        requests = _history_request_rows(
            year_samples,
            lookback_days=cfg.history_lookback_days,
            include_current_day=cfg.include_current_day,
        )
        existing = _existing_year_shard(cfg.output_path, int(year))
        complete_keys = _complete_history_keys(existing)
        resolved_keys = _resolved_history_keys(existing)
        request_keys = list(
            zip(
                requests["sample_id"].astype(int).tolist(),
                requests["lag_days"].astype(int).tolist(),
                strict=False,
            )
        )
        pending_mask = [key not in resolved_keys for key in request_keys]
        pending = requests.loc[pending_mask].reset_index(drop=True)
        if pending.empty:
            logger.info("stage4 year=%d already complete (%s)", year, year_path)
            continue

        logger.info(
            "stage4 year=%d pending_history_rows=%d / total_history_rows=%d "
            "(complete=%d resolved=%d)",
            year,
            len(pending),
            len(requests),
            len(complete_keys),
            len(resolved_keys),
        )
        buffered_rows: list[pd.DataFrame] = []
        unique_dates = sorted(pending["history_date"].unique())
        for i, history_day in enumerate(unique_dates, start=1):
            day_ts = pd.Timestamp(history_day)
            day_pending = pending[pending["history_date"] == day_ts]

            era5_image = _era5_image_for_day(day_ts, cfg.stage1)
            if era5_image is None:
                logger.warning(
                    "stage4 history_date=%s no ERA5 image; writing diagnosed "
                    "atmospheric gaps for %d history rows",
                    day_ts.strftime("%Y-%m-%d"),
                    len(day_pending),
                )
                atmosphere = pd.DataFrame(
                    {"sample_id": day_pending["sample_id"].astype(int).to_numpy()}
                )
                for band in TEMPORAL_ATMOSPHERIC_BANDS:
                    atmosphere[band] = np.nan
            else:
                era5_raw = _sample_one_day(
                    era5_image,
                    day_pending["lon"].to_numpy(),
                    day_pending["lat"].to_numpy(),
                    day_pending["sample_id"].to_numpy(),
                    bands=cfg.stage1.bands,
                    chunk_size=cfg.chunk_size,
                )
                atmosphere = _derive_history_atmospheric_features(era5_raw)

            surface_result = _modis_surface_image(day_ts, cfg.stage2)
            if surface_result.image is None:
                logger.warning(
                    "stage4 history_date=%s no complete MODIS surface image; "
                    "writing diagnosed surface gaps for %d history rows; "
                    "source_selection=%s",
                    day_ts.strftime("%Y-%m-%d"),
                    len(day_pending),
                    _surface_selection_summary(surface_result),
                )
                surface = pd.DataFrame(
                    {"sample_id": day_pending["sample_id"].astype(int).to_numpy()}
                )
                for band in SURFACE_RAW_BANDS:
                    surface[band] = np.nan
            else:
                surface = _sample_surface_bands_independently(
                    surface_result,
                    day_pending["lon"].to_numpy(),
                    day_pending["lat"].to_numpy(),
                    day_pending["sample_id"].to_numpy(),
                    chunk_size=cfg.chunk_size,
                )
            surface_cols = [
                col for col in ("sample_id", *SURFACE_RAW_BANDS) if col in surface
            ]
            surface = surface[surface_cols]

            sampled = atmosphere.merge(surface, on="sample_id", how="outer")
            sampled = day_pending[
                ["sample_id", "date", "covariate_date", "history_date", "lag_days"]
            ].merge(sampled, on="sample_id", how="left")
            sampled = _annotate_stage4_history_gaps(sampled)
            coverage = _stage4_history_sample_coverage(sampled)
            if int(coverage["missing_any"]):
                logger.warning(
                    "stage4 history_date=%s samples=%d source_selection=%s "
                    "coverage=%s",
                    day_ts.strftime("%Y-%m-%d"),
                    len(day_pending),
                    _surface_selection_summary(surface_result),
                    coverage,
                )
            else:
                logger.info(
                    "stage4 history_date=%s samples=%d coverage=%s",
                    day_ts.strftime("%Y-%m-%d"),
                    len(day_pending),
                    coverage,
                )
            buffered_rows.append(sampled)

            if i % 10 == 0:
                logger.info(
                    "stage4 year=%d progress=%d/%d history dates",
                    year,
                    i,
                    len(unique_dates),
                )
            if i % max(1, cfg.checkpoint_every_history_dates) == 0:
                existing = _write_stage4_year_checkpoint(
                    year_path=year_path,
                    existing=existing,
                    buffered_rows=buffered_rows,
                    total_requests=len(requests),
                    year=int(year),
                    reason=f"history_dates_{i}_of_{len(unique_dates)}",
                )
                buffered_rows = []

        if not buffered_rows:
            if year_path.exists():
                logger.info(
                    "stage4 year=%d no final buffered rows after checkpoints", year
                )
                continue
            logger.warning("stage4 year=%d produced no new history rows", year)
            continue

        _write_stage4_year_checkpoint(
            year_path=year_path,
            existing=existing,
            buffered_rows=buffered_rows,
            total_requests=len(requests),
            year=int(year),
            reason="final",
        )

    shards = [
        _shard_path(cfg.output_path, int(y))
        for y in target_years
        if _shard_path(cfg.output_path, int(y)).exists()
    ]
    if shards:
        combined = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
        combined.to_parquet(cfg.output_path, index=False)
        logger.info(
            "wrote %s (rows=%d) combined from %d shards",
            cfg.output_path,
            len(combined),
            len(shards),
        )
    return cfg.output_path


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract Stage k GEE covariates over a samples parquet."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to a stage YAML file (extends config.yaml).",
    )
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument(
        "--samples-path",
        type=Path,
        default=None,
        help="Override the default training samples parquet (e.g. AOI test set).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Override the default extracted covariates parquet.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    root = _project_root()
    base_payload = _load_yaml(root / "config" / "config.yaml")
    stage_payload = _load_yaml(args.config)
    payload = {
        **base_payload,
        **{k: v for k, v in stage_payload.items() if k != "extends"},
    }
    if "stage1" in stage_payload:
        payload["stage1"] = {
            **(base_payload.get("stage1") or {}),
            **stage_payload["stage1"],
        }
    if "stage2" in stage_payload:
        payload["stage2"] = {
            **(base_payload.get("stage2") or {}),
            **stage_payload["stage2"],
        }
    if "stage3" in stage_payload:
        payload["stage3"] = {
            **(base_payload.get("stage3") or {}),
            **stage_payload["stage3"],
        }
    if "stage4" in stage_payload:
        payload["stage4"] = {
            **(base_payload.get("stage4") or {}),
            **stage_payload["stage4"],
        }
    if "ewma" in stage_payload:
        payload["ewma"] = {
            **(base_payload.get("ewma") or {}),
            **stage_payload["ewma"],
        }
    if args.stage == 1:
        cfg = Stage1ExtractorConfig.from_yaml(root, payload)
    elif args.stage == 2:
        cfg = Stage2ExtractorConfig.from_yaml(root, payload)
    elif args.stage == 3:
        cfg = Stage3ExtractorConfig.from_yaml(root, payload)
    elif args.stage == 4:
        cfg = Stage4ExtractorConfig.from_yaml(root, payload)
    else:
        logger.error("Stage %d extraction is not wired in this release.", args.stage)
        return 2
    if args.samples_path is not None:
        sp = args.samples_path
        cfg = replace(cfg, samples_path=sp if sp.is_absolute() else (root / sp))
    if args.output_path is not None:
        op = args.output_path
        cfg = replace(cfg, output_path=op if op.is_absolute() else (root / op))
    try:
        if args.stage == 1:
            extract_stage1(cfg)
        elif args.stage == 2:
            extract_stage2(cfg)
        elif args.stage == 3:
            extract_stage3(cfg)
        elif args.stage == 4:
            extract_stage4(cfg)
        else:
            logger.error(
                "Stage %d extraction is not wired in this release.", args.stage
            )
            return 2
    except Exception as exc:
        logger.exception("extract_stage%d failed: %s", args.stage, exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
