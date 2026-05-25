# src/data/sample_aoi_absences.py
"""Build the dedicated AOI test set: positives + pseudo-absences inside UC+ZA.

This module is the test-side counterpart of `sample_absences.py`. While Phase 1b
*excludes* the UC+ZA polygons from the global training base (constraint 4 in
the public data pipeline), this module inverts that constraint: it
restricts both positives and absences to the union of the configured AOI
polygons (UC + ZA per `aois.cnuc_codes` in `config/config.yaml`).

Steps (per AOI):

1. Filter all confirmed BDQueimadas positives that fall inside UC+ZA.
2. Reject-sample pseudo-absences inside UC+ZA at the configured 1:N ratio,
   honoring the same fire-season window and 5 km same-day collision buffer
   as Phase 1b. MapBiomas exclusion is enforced via the same chunked GEE
   `sampleRegions` call used by Phase 1b.
3. Combine into one parquet and tag each row with its `aoi_id`.

The resulting parquet is reused unchanged by stages 1-4: only the feature
columns differ per stage. This guarantees that per-stage PR-AUC deltas
isolate the marginal value of the variable family rather than test-sample
variability.

Output: `data/interim/aoi_test_samples.parquet` with columns
`(date, lat, lon, label, aoi_id, landcover_class, landcover_year_used)`.
Driven by `make sample-aoi-test`.
"""

from __future__ import annotations

import argparse
import json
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

from src.config.sampling import AOITestConfig
from src.data.aoi_loader import (
    AOILayers,
    aoi_specs_from_yaml,
    load_aoi_layers,
)
from src.data.sample_absences import (
    _sample_landcover,
    build_daily_trees,
    random_dates_for_years,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

CNUC_DEFAULT_SHP = (
    "data/raw/cnuc/shapefiles/cnuc_2026_03_atualizado/" "cnuc_2026_03_atualizado.shp"
)


@dataclass(frozen=True)
class AOISamplerInputs:
    """Resolved inputs for the AOI test sampler. Mirrors `SamplerInputs`."""

    positives_in_aoi: pd.DataFrame  # already filtered to UC+ZA
    aois: AOILayers
    aoi_geoms_metric: dict[str, BaseGeometry]
    target_crs: str
    metric_crs: str
    fire_season_months: tuple[int, ...]
    buffer_km: float
    ratio: int
    rng_seed: int
    oversampling_factor: int
    max_iterations: int
    landcover_exclude_classes: frozenset[int]
    landcover_gee_asset: str
    landcover_band_prefix: str
    landcover_latest_band_year: int
    landcover_chunk_size: int
    gee_cloud_project: str


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def filter_positives_in_aois(positives: pd.DataFrame, aois: AOILayers) -> pd.DataFrame:
    """Spatial join: keep only positives strictly inside any UC+ZA polygon."""
    if positives.empty:
        return positives.assign(aoi_id=pd.Series(dtype="object"))
    pts = gpd.GeoDataFrame(
        positives.copy(),
        geometry=gpd.points_from_xy(positives["lon"], positives["lat"]),
        crs="EPSG:4326",
    ).to_crs(aois.crs)
    combined = aois.combined[["aoi_id", "geometry"]]
    joined = gpd.sjoin(pts, combined, predicate="within", how="inner")
    joined = joined.drop(columns=[c for c in ("index_right",) if c in joined.columns])
    out = pd.DataFrame(joined.drop(columns="geometry"))
    return out.reset_index(drop=True)


def _sample_points_in_geom(
    geom_metric: BaseGeometry,
    n_points: int,
    rng: np.random.Generator,
) -> list[Point]:
    """Reject-sample uniformly inside a single AOI polygon (metric CRS)."""
    prepared = prep(geom_metric)
    minx, miny, maxx, maxy = geom_metric.bounds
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
            if not prepared.contains(point):
                continue
            points.append(point)
            if len(points) == n_points:
                break
        attempts += batch
    if len(points) < n_points:
        raise RuntimeError(
            f"Could only sample {len(points):,} of {n_points:,} points after "
            f"{attempts:,} attempts inside AOI."
        )
    return points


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


def _generate_absences_for_aoi(
    aoi_id: str,
    aoi_geom_metric: BaseGeometry,
    aoi_positives: pd.DataFrame,
    inputs: AOISamplerInputs,
    rng: np.random.Generator,
    *,
    sample_landcover: bool,
) -> pd.DataFrame:
    """Generate (ratio * n_positives) absences inside one AOI polygon."""
    if aoi_positives.empty:
        logger.warning("aoi=%s has zero positives; skipping absence sampling.", aoi_id)
        return pd.DataFrame(
            columns=[
                "date",
                "lat",
                "lon",
                "label",
                "aoi_id",
                "landcover_class",
                "landcover_year_used",
            ]
        )

    positive_years = pd.to_datetime(aoi_positives["date"]).dt.year.to_numpy()
    pending_years = np.repeat(positive_years, inputs.ratio)
    rng.shuffle(pending_years)

    positives_for_tree = aoi_positives[["date", "lat", "lon"]].copy()
    daily_trees = build_daily_trees(positives_for_tree, inputs.metric_crs)

    accepted_frames: list[pd.DataFrame] = []
    buffer_m = float(inputs.buffer_km) * 1_000.0
    iteration = 0

    while len(pending_years) > 0 and iteration < inputs.max_iterations:
        iteration += 1
        repeats = max(1, int(inputs.oversampling_factor))
        slot_ids = np.repeat(np.arange(len(pending_years)), repeats)
        batch_size = len(slot_ids)
        batch_years = pending_years[slot_ids]

        points = _sample_points_in_geom(aoi_geom_metric, batch_size, rng)
        points_metric = gpd.GeoDataFrame(geometry=points, crs=inputs.metric_crs)
        dates = random_dates_for_years(batch_years, rng, inputs.fire_season_months)

        keep = _collision_free_mask(points_metric, dates, daily_trees, buffer_m)
        if not keep.any():
            logger.info(
                "aoi=%s iter=%d no collision-free candidates yet",
                aoi_id,
                iteration,
            )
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
            from src.data.sample_absences import SamplerInputs as _LC

            landcover_class = _sample_landcover(
                survivors_lonlat,
                survivors_years,
                _LC(  # type: ignore[arg-type]
                    positives=pd.DataFrame(),
                    mask_metric=gpd.GeoDataFrame(),
                    holdout_metric=None,  # unused inside _sample_landcover
                    aois=inputs.aois,
                    metric_crs=inputs.metric_crs,
                    fire_season_months=inputs.fire_season_months,
                    buffer_km=inputs.buffer_km,
                    ratio=inputs.ratio,
                    rng_seed=inputs.rng_seed,
                    oversampling_factor=inputs.oversampling_factor,
                    max_iterations=inputs.max_iterations,
                    landcover_gee_asset=inputs.landcover_gee_asset,
                    landcover_band_prefix=inputs.landcover_band_prefix,
                    landcover_latest_band_year=inputs.landcover_latest_band_year,
                    landcover_exclude_classes=inputs.landcover_exclude_classes,
                    landcover_chunk_size=inputs.landcover_chunk_size,
                    gee_cloud_project=inputs.gee_cloud_project,
                ),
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

        # Greedy slot-filling: at most one survivor per pending slot.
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
                    "aoi_id": aoi_id,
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
            "aoi=%s iter=%d accepted=%s remaining=%s",
            aoi_id,
            iteration,
            f"{len(accepted_slots):,}",
            f"{len(pending_years):,}",
        )

    if len(pending_years) > 0:
        raise RuntimeError(
            f"aoi={aoi_id}: could not fill all absence slots. "
            f"remaining={len(pending_years):,}. Raise oversampling or max_iterations."
        )
    return (
        pd.concat(accepted_frames, ignore_index=True)
        if accepted_frames
        else (
            pd.DataFrame(
                columns=[
                    "date",
                    "lat",
                    "lon",
                    "label",
                    "aoi_id",
                    "landcover_class",
                    "landcover_year_used",
                ]
            )
        )
    )


def _resolve_inputs(cfg: AOITestConfig) -> AOISamplerInputs:
    payload = _load_yaml(cfg.config_path)
    aoi_specs = aoi_specs_from_yaml(payload)
    raw_dir = cfg.root / "data" / "raw"
    cnuc_shp = cfg.root / payload.get("cnuc", {}).get("shp_path", CNUC_DEFAULT_SHP)
    aois = load_aoi_layers(
        aoi_specs,
        cnuc_shp_path=cnuc_shp,
        raw_dir=raw_dir,
        target_crs=cfg.target_crs,
    )

    combined_metric = aois.combined.to_crs(cfg.metric_crs)
    aoi_geoms_metric = {
        str(row["aoi_id"]): row.geometry for _, row in combined_metric.iterrows()
    }

    positives = pd.read_parquet(cfg.positives_source_path)
    if "label" not in positives.columns:
        positives = positives.assign(label=1)
    positives_in_aoi = filter_positives_in_aois(positives, aois)
    return AOISamplerInputs(
        positives_in_aoi=positives_in_aoi,
        aois=aois,
        aoi_geoms_metric=aoi_geoms_metric,
        target_crs=cfg.target_crs,
        metric_crs=cfg.metric_crs,
        fire_season_months=cfg.fire_season_months,
        buffer_km=cfg.buffer_km,
        ratio=cfg.ratio,
        rng_seed=cfg.rng_seed,
        oversampling_factor=cfg.oversampling_factor,
        max_iterations=cfg.max_iterations,
        landcover_exclude_classes=frozenset(cfg.landcover_exclude_classes),
        landcover_gee_asset=cfg.landcover_gee_asset,
        landcover_band_prefix=cfg.landcover_band_prefix,
        landcover_latest_band_year=cfg.landcover_latest_band_year,
        landcover_chunk_size=cfg.landcover_chunk_size,
        gee_cloud_project=cfg.gee_cloud_project,
    )


def _shape_positives_for_output(positives: pd.DataFrame) -> pd.DataFrame:
    cols = ["date", "lat", "lon", "label", "aoi_id"]
    df = positives.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if "label" not in df.columns:
        df["label"] = 1
    df["label"] = df["label"].astype("int8")
    if "landcover_class" not in df.columns:
        df["landcover_class"] = -1
    if "landcover_year_used" not in df.columns:
        df["landcover_year_used"] = pd.to_datetime(df["date"]).dt.year
    keep = [*cols, "landcover_class", "landcover_year_used"]
    return df[keep].copy()


def run(
    cfg: AOITestConfig,
    *,
    skip_landcover: bool = False,
) -> Path:
    """End-to-end: filter AOI positives, sample absences per AOI, write parquet."""
    if not cfg.positives_source_path.exists():
        raise FileNotFoundError(
            f"Missing positives parquet: {cfg.positives_source_path}. "
            "Run `make refine-positives` first."
        )

    inputs = _resolve_inputs(cfg)
    rng = np.random.default_rng(cfg.rng_seed)

    positives_out_frames: list[pd.DataFrame] = []
    absences_frames: list[pd.DataFrame] = []
    summary_per_aoi: list[dict] = []
    for aoi_id, geom_metric in inputs.aoi_geoms_metric.items():
        aoi_positives = inputs.positives_in_aoi[
            inputs.positives_in_aoi["aoi_id"] == aoi_id
        ].copy()
        n_pos = len(aoi_positives)
        logger.info("aoi=%s positives_inside=%d", aoi_id, n_pos)
        if n_pos > 0:
            positives_out_frames.append(_shape_positives_for_output(aoi_positives))
        absences = _generate_absences_for_aoi(
            aoi_id=aoi_id,
            aoi_geom_metric=geom_metric,
            aoi_positives=aoi_positives,
            inputs=inputs,
            rng=rng,
            sample_landcover=not skip_landcover,
        )
        absences_frames.append(absences)
        summary_per_aoi.append(
            {"aoi_id": aoi_id, "positives": n_pos, "absences": len(absences)}
        )

    cfg.aoi_positives_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.samples_path.parent.mkdir(parents=True, exist_ok=True)

    if positives_out_frames:
        all_pos = pd.concat(positives_out_frames, ignore_index=True)
    else:
        all_pos = pd.DataFrame(
            columns=[
                "date",
                "lat",
                "lon",
                "label",
                "aoi_id",
                "landcover_class",
                "landcover_year_used",
            ]
        )
    all_neg = (
        pd.concat(absences_frames, ignore_index=True)
        if absences_frames
        else pd.DataFrame(columns=all_pos.columns)
    )

    all_pos.to_parquet(cfg.aoi_positives_path, index=False)
    combined = pd.concat([all_pos, all_neg], ignore_index=True)
    order = np.random.default_rng(cfg.rng_seed).permutation(len(combined))
    combined = combined.iloc[order].reset_index(drop=True)
    combined["date"] = pd.to_datetime(combined["date"]).dt.normalize()
    combined.to_parquet(cfg.samples_path, index=False)

    cfg.audit_report.parent.mkdir(parents=True, exist_ok=True)
    cfg.audit_report.write_text(
        json.dumps(
            {
                "samples_path": str(cfg.samples_path),
                "aoi_positives_path": str(cfg.aoi_positives_path),
                "ratio_target": cfg.ratio,
                "buffer_km": cfg.buffer_km,
                "rng_seed": cfg.rng_seed,
                "fire_season_months": list(cfg.fire_season_months),
                "per_aoi": summary_per_aoi,
                "totals": {
                    "positives": int((combined["label"] == 1).sum()),
                    "absences": int((combined["label"] == 0).sum()),
                    "rows": int(len(combined)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info(
        "wrote %s (rows=%s; positives=%s; absences=%s)",
        cfg.samples_path,
        f"{len(combined):,}",
        f"{int((combined['label'] == 1).sum()):,}",
        f"{int((combined['label'] == 0).sum()):,}",
    )
    return cfg.samples_path


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the dedicated AOI test set (positives + 1:N absences inside UC+ZA)."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--skip-landcover",
        action="store_true",
        help="Bypass MapBiomas constraint (testing only; output will not be production-grade).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        run(AOITestConfig.from_yaml(args.config), skip_landcover=args.skip_landcover)
    except Exception as exc:
        logger.exception("sample_aoi_absences failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
