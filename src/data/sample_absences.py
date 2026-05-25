# src/data/sample_absences.py
"""Phase 1b: generate pseudo-absence points under the 5-constraint contract.

For every absence point in Phase 1b:

1. Inside Cerrado-MG (vector mask).
2. Outside excluded MapBiomas classes (dynamic per-year sampling, parity with
   Phase 1a step 2; uses the same `latest_band_year` fallback).
3. More than `phase1.cluster_distance_km` km from every same-day positive.
4. Outside the union of target UC + ZA polygons (spatial hold-out; RPPNs
   contribute UC-only).
5. Date drawn uniformly from `phase1.fire_season_months`, with per-positive
   year stratification preserving the Phase 1a year distribution.

Outputs `data/interim/spatiotemporal_samples.parquet` with columns
`(date, lat, lon, label, landcover_class, landcover_year_used)`. Drives
`make sample-absences`. Audited by `src.auditing.audit_samples`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
from shapely.prepared import prep

from src.config.sampling import Phase1Config
from src.data.aoi_loader import (
    AOILayers,
    aoi_specs_from_yaml,
    load_aoi_layers,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

CNUC_DEFAULT_SHP = (
    "data/raw/cnuc/shapefiles/cnuc_2026_03_atualizado/" "cnuc_2026_03_atualizado.shp"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SamplerInputs:
    """All inputs the sampler needs, resolved once."""

    positives: pd.DataFrame
    mask_metric: gpd.GeoDataFrame
    holdout_metric: BaseGeometry
    aois: AOILayers
    metric_crs: str
    fire_season_months: tuple[int, ...]
    buffer_km: float
    ratio: int
    rng_seed: int
    oversampling_factor: int
    max_iterations: int
    landcover_gee_asset: str
    landcover_band_prefix: str
    landcover_latest_band_year: int
    landcover_exclude_classes: frozenset[int]
    landcover_chunk_size: int
    gee_cloud_project: str


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _positive_points_metric(
    positives: pd.DataFrame, metric_crs: str
) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        positives.copy(),
        geometry=gpd.points_from_xy(positives["lon"], positives["lat"]),
        crs="EPSG:4326",
    ).to_crs(metric_crs)


def build_daily_trees(
    positives: pd.DataFrame, metric_crs: str
) -> dict[pd.Timestamp, cKDTree]:
    """One KDTree per positive-fire date in the configured metric CRS."""
    gdf = _positive_points_metric(positives, metric_crs)
    trees: dict[pd.Timestamp, cKDTree] = {}
    for date, group in gdf.groupby(pd.to_datetime(gdf["date"]).dt.normalize()):
        coords = np.column_stack(
            [group.geometry.x.to_numpy(), group.geometry.y.to_numpy()]
        )
        trees[pd.Timestamp(date)] = cKDTree(coords)
    return trees


def random_dates_for_years(
    years: np.ndarray,
    rng: np.random.Generator,
    fire_season_months: tuple[int, ...],
) -> pd.Series:
    """Draw a date inside the configured fire-season for each year.

    Constraint 5 of the Phase 1b contract: dates must come from
    `fire_season_months`; per-positive year stratification is preserved by
    drawing one date per input year value.
    """
    if not fire_season_months:
        raise ValueError("fire_season_months must be non-empty")
    months = sorted(set(int(m) for m in fire_season_months))
    out: list[pd.Timestamp] = []
    for year in years.astype(int):
        # Build the exact set of valid days for this year and the configured
        # months. Keeps month-length variance correct (handles leap years).
        starts = [pd.Timestamp(year=int(year), month=int(m), day=1) for m in months]
        ends = [(s + pd.offsets.MonthEnd(0)) for s in starts]
        intervals = list(zip(starts, ends))
        n_days_per = [(e - s).days + 1 for s, e in intervals]
        cum = np.cumsum(n_days_per)
        total = int(cum[-1])
        offset = int(rng.integers(0, total))
        # Find which month interval the offset falls into.
        bucket = int(np.searchsorted(cum, offset, side="right"))
        prior = int(cum[bucket - 1]) if bucket > 0 else 0
        within = offset - prior
        out.append(intervals[bucket][0] + pd.Timedelta(days=int(within)))
    return pd.Series(out, dtype="datetime64[ns]")


def _sample_points_metric(
    mask_metric: gpd.GeoDataFrame,
    holdout_metric: BaseGeometry,
    n_points: int,
    rng: np.random.Generator,
) -> gpd.GeoDataFrame:
    """Reject-sample uniformly inside the mask, excluding the AOI hold-out."""
    union = mask_metric.geometry.union_all()
    prepared_mask = prep(union)
    prepared_holdout = prep(holdout_metric) if holdout_metric is not None else None
    minx, miny, maxx, maxy = union.bounds
    points: list[Point] = []
    attempts = 0
    max_attempts = max(20_000, n_points * 400)
    while len(points) < n_points and attempts < max_attempts:
        remaining = n_points - len(points)
        batch = max(remaining * 4, 2_000)
        xs = rng.uniform(minx, maxx, size=batch)
        ys = rng.uniform(miny, maxy, size=batch)
        for x, y in zip(xs, ys):
            point = Point(float(x), float(y))
            if not prepared_mask.contains(point):
                continue
            if prepared_holdout is not None and prepared_holdout.contains(point):
                continue
            points.append(point)
            if len(points) == n_points:
                break
        attempts += batch
    if len(points) < n_points:
        raise RuntimeError(
            f"Could only sample {len(points):,} of {n_points:,} points after "
            f"{attempts:,} attempts (mask + AOI hold-out)."
        )
    return gpd.GeoDataFrame(geometry=points, crs=mask_metric.crs)


def _collision_free_mask(
    candidate_points_metric: gpd.GeoDataFrame,
    candidate_dates: pd.Series,
    daily_trees: dict[pd.Timestamp, cKDTree],
    buffer_m: float,
) -> np.ndarray:
    keep = np.ones(len(candidate_points_metric), dtype=bool)
    coords = np.column_stack(
        [
            candidate_points_metric.geometry.x.to_numpy(),
            candidate_points_metric.geometry.y.to_numpy(),
        ]
    )
    normalized_dates = pd.to_datetime(candidate_dates).dt.normalize()
    for date in normalized_dates.unique():
        tree = daily_trees.get(pd.Timestamp(date))
        if tree is None:
            continue
        idx = np.flatnonzero(normalized_dates == date)
        distances, _indices = tree.query(coords[idx], distance_upper_bound=buffer_m)
        keep[idx] = ~np.isfinite(distances)
    return keep


# ---------------------------------------------------------------------------
# MapBiomas server-side land-cover sampling for absences (constraint 2)
# ---------------------------------------------------------------------------


def _sample_landcover(
    candidate_lonlat: np.ndarray,
    candidate_years: np.ndarray,
    cfg: SamplerInputs,
) -> np.ndarray:
    """Server-side MapBiomas Collection 9 sampling, batched per year.

    Returns an int array of `landcover_class` codes aligned with the input.
    Uses the same dynamic per-year sampling as Phase 1a step 2 (latest year
    falls back to `landcover_latest_band_year`). One `getInfo` call per chunk
    of `landcover_chunk_size` candidates within the same year band.
    """
    import ee  # local import: GEE only required when sampling absences

    if cfg.gee_cloud_project:
        ee.Initialize(project=cfg.gee_cloud_project)
    else:
        ee.Initialize()

    image = ee.Image(cfg.landcover_gee_asset)
    classes = np.full(len(candidate_lonlat), -1, dtype=np.int64)
    capped = np.minimum(candidate_years, cfg.landcover_latest_band_year)
    for year in np.unique(capped):
        idx = np.flatnonzero(capped == year)
        band = f"{cfg.landcover_band_prefix}{int(year)}"
        band_image = image.select(band)
        for chunk_start in range(0, len(idx), cfg.landcover_chunk_size):
            chunk_idx = idx[chunk_start : chunk_start + cfg.landcover_chunk_size]
            features = [
                ee.Feature(
                    ee.Geometry.Point(
                        [float(candidate_lonlat[i, 0]), float(candidate_lonlat[i, 1])]
                    ),
                    {"_local_id": int(i)},
                )
                for i in chunk_idx
            ]
            fc = ee.FeatureCollection(features)
            sampled = band_image.sampleRegions(
                collection=fc,
                properties=["_local_id"],
                scale=30,
                projection="EPSG:4326",
                tileScale=4,
            )
            payload = sampled.getInfo()
            for feat in payload.get("features", []):
                props = feat.get("properties", {})
                local_id = int(props.get("_local_id", -1))
                value = props.get(band)
                if local_id >= 0 and value is not None:
                    classes[local_id] = int(value)
    return classes


# ---------------------------------------------------------------------------
# Main sampling routine
# ---------------------------------------------------------------------------


def generate_absences(
    inputs: SamplerInputs,
    *,
    sample_landcover: bool = True,
) -> pd.DataFrame:
    """Generate pseudo-absences honoring all 5 Phase 1b constraints."""
    if inputs.positives.empty:
        raise ValueError("Cannot sample absences without positive fires.")

    rng = np.random.default_rng(inputs.rng_seed)
    positive_years = pd.to_datetime(inputs.positives["date"]).dt.year.to_numpy()
    pending_years = np.repeat(positive_years, inputs.ratio)
    rng.shuffle(pending_years)

    daily_trees = build_daily_trees(inputs.positives, inputs.metric_crs)
    accepted_frames: list[pd.DataFrame] = []
    buffer_m = float(inputs.buffer_km) * 1_000.0
    iteration = 0

    while len(pending_years) > 0 and iteration < inputs.max_iterations:
        iteration += 1
        repeats = max(1, int(inputs.oversampling_factor))
        slot_ids = np.repeat(np.arange(len(pending_years)), repeats)
        batch_size = len(slot_ids)
        batch_years = pending_years[slot_ids]

        points_metric = _sample_points_metric(
            inputs.mask_metric,
            inputs.holdout_metric,
            batch_size,
            rng,
        )
        dates = random_dates_for_years(batch_years, rng, inputs.fire_season_months)

        keep = _collision_free_mask(points_metric, dates, daily_trees, buffer_m)
        if not keep.any():
            logger.info("iteration=%d no collision-free candidates yet", iteration)
            continue

        survivors_idx = np.flatnonzero(keep)
        survivors_points = points_metric.iloc[survivors_idx].to_crs("EPSG:4326")
        survivors_lonlat = np.column_stack(
            [
                survivors_points.geometry.x.to_numpy(),
                survivors_points.geometry.y.to_numpy(),
            ]
        )
        survivors_dates = dates.iloc[survivors_idx].reset_index(drop=True)
        survivors_years = pd.to_datetime(survivors_dates).dt.year.to_numpy()

        if sample_landcover:
            landcover_class = _sample_landcover(
                survivors_lonlat,
                survivors_years,
                inputs,
            )
            valid_mask = (landcover_class >= 0) & (
                ~np.isin(
                    landcover_class,
                    np.fromiter(inputs.landcover_exclude_classes, dtype=np.int64),
                )
            )
            survivors_idx = survivors_idx[valid_mask]
            survivors_lonlat = survivors_lonlat[valid_mask]
            survivors_dates = survivors_dates[valid_mask].reset_index(drop=True)
            survivors_years = survivors_years[valid_mask]
            landcover_class = landcover_class[valid_mask]
        else:
            landcover_class = np.full(len(survivors_idx), -1, dtype=np.int64)

        # Greedy slot-filling: at most one survivor per pending positive slot.
        accepted_slots: list[int] = []
        seen: set[int] = set()
        keep_mask = np.zeros(len(survivors_idx), dtype=bool)
        for local_pos, candidate_idx in enumerate(survivors_idx):
            slot = int(slot_ids[candidate_idx])
            if slot in seen:
                continue
            seen.add(slot)
            accepted_slots.append(slot)
            keep_mask[local_pos] = True

        if keep_mask.any():
            accepted_lonlat = survivors_lonlat[keep_mask]
            accepted_dates = survivors_dates.iloc[keep_mask].reset_index(drop=True)
            accepted_classes = landcover_class[keep_mask]
            accepted_years = pd.to_datetime(accepted_dates).dt.year.to_numpy()
            accepted_year_used = np.minimum(
                accepted_years, inputs.landcover_latest_band_year
            )
            accepted = pd.DataFrame(
                {
                    "date": accepted_dates,
                    "lat": accepted_lonlat[:, 1],
                    "lon": accepted_lonlat[:, 0],
                    "label": pd.Series(
                        0, index=range(len(accepted_dates)), dtype="int8"
                    ),
                    "landcover_class": accepted_classes.astype("int32"),
                    "landcover_year_used": accepted_year_used.astype("int32"),
                }
            )
            accepted_frames.append(accepted)

        if accepted_slots:
            mask = np.ones(len(pending_years), dtype=bool)
            mask[accepted_slots] = False
            pending_years = pending_years[mask]

        logger.info(
            "iteration=%d accepted=%s remaining=%s",
            iteration,
            f"{len(accepted_slots):,}",
            f"{len(pending_years):,}",
        )

    if len(pending_years) > 0:
        raise RuntimeError(
            f"Could not generate all absences. remaining={len(pending_years):,} "
            f"(reduce ratio, raise oversampling, or extend max_iterations)."
        )
    return pd.concat(accepted_frames, ignore_index=True)


def build_samples(
    positives: pd.DataFrame,
    absences: pd.DataFrame,
    *,
    seed: int,
) -> pd.DataFrame:
    pos_keep = ["date", "lat", "lon", "label", "landcover_class", "landcover_year_used"]
    pos = positives.copy()
    if "label" not in pos.columns:
        pos["label"] = pd.Series(1, index=pos.index, dtype="int8")
    pos = pos[pos_keep].copy()
    pos["date"] = pd.to_datetime(pos["date"]).dt.normalize()
    pos["label"] = pos["label"].astype("int8")
    neg = absences[pos_keep].copy()
    neg["date"] = pd.to_datetime(neg["date"]).dt.normalize()
    neg["label"] = neg["label"].astype("int8")
    combined = pd.concat([pos, neg], ignore_index=True)
    order = np.random.default_rng(seed).permutation(len(combined))
    return combined.iloc[order].reset_index(drop=True)


def _resolve_inputs(cfg: Phase1Config) -> SamplerInputs:
    payload = _load_yaml(cfg.config_path)
    aoi_specs = aoi_specs_from_yaml(payload)

    cnuc_shp = (
        cfg.root / payload.get("cnuc", {}).get("shp_path", CNUC_DEFAULT_SHP)
        if "cnuc" in payload
        else cfg.root / CNUC_DEFAULT_SHP
    )
    raw_dir = cfg.root / "data" / "raw"
    aois = load_aoi_layers(
        aoi_specs,
        cnuc_shp_path=cnuc_shp,
        raw_dir=raw_dir,
        target_crs=cfg.target_crs,
    )

    holdout_4326 = aois.holdout_geometry()
    holdout_metric = (
        gpd.GeoSeries([holdout_4326], crs=cfg.target_crs).to_crs(cfg.metric_crs).iloc[0]
    )

    positives = pd.read_parquet(cfg.positives_path)
    if "label" not in positives.columns:
        positives = positives.assign(label=1)
    if "landcover_class" not in positives.columns:
        positives = positives.assign(landcover_class=-1)
    if "landcover_year_used" not in positives.columns:
        positives = positives.assign(
            landcover_year_used=pd.to_datetime(positives["date"]).dt.year.clip(
                upper=cfg.landcover_latest_band_year
            )
        )

    mask_metric = gpd.read_file(cfg.mask_path).to_crs(cfg.metric_crs)

    return SamplerInputs(
        positives=positives,
        mask_metric=mask_metric,
        holdout_metric=holdout_metric,
        aois=aois,
        metric_crs=cfg.metric_crs,
        fire_season_months=cfg.fire_season_months,
        buffer_km=cfg.buffer_km,
        ratio=cfg.ratio,
        rng_seed=cfg.rng_seed,
        oversampling_factor=cfg.oversampling_factor,
        max_iterations=cfg.max_iterations,
        landcover_gee_asset=cfg.landcover_gee_asset,
        landcover_band_prefix=cfg.landcover_band_prefix,
        landcover_latest_band_year=cfg.landcover_latest_band_year,
        landcover_exclude_classes=frozenset(cfg.landcover_exclude_classes),
        landcover_chunk_size=cfg.landcover_gee_sample_chunk_size,
        gee_cloud_project=cfg.gee_cloud_project,
    )


def run(
    cfg: Phase1Config,
    *,
    skip_landcover: bool = False,
) -> Path:
    if not cfg.positives_path.exists():
        raise FileNotFoundError(
            f"Missing positives: {cfg.positives_path}. Run `make refine-positives`."
        )
    inputs = _resolve_inputs(cfg)
    absences = generate_absences(inputs, sample_landcover=not skip_landcover)
    samples = build_samples(inputs.positives, absences, seed=cfg.rng_seed)
    cfg.samples_path.parent.mkdir(parents=True, exist_ok=True)
    samples.to_parquet(cfg.samples_path, index=False)
    logger.info(
        "wrote %s (rows=%s; positives=%s; absences=%s)",
        cfg.samples_path,
        f"{len(samples):,}",
        f"{int((samples['label'] == 1).sum()):,}",
        f"{int((samples['label'] == 0).sum()):,}",
    )
    return cfg.samples_path


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 1b pseudo-absence sampler (5-constraint contract)."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--skip-landcover",
        action="store_true",
        help="Bypass MapBiomas constraint (testing only; output will fail audit).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        run(Phase1Config.from_yaml(args.config), skip_landcover=args.skip_landcover)
    except Exception as exc:
        logger.exception("sample_absences failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
