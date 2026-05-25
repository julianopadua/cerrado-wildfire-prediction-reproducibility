# src/auditing/audit_samples.py
"""Hard audit for the Phase 1b spatiotemporal sample dataset.

Asserts every binding constraint from the public data pipeline:

1. Inside Cerrado-MG.
2. landcover_class not in `phase1.landcover.exclude_classes`, and
   `landcover_year_used == min(date.year, latest_band_year)`.
3. Same-day positive-negative collisions within `sampling.buffer_km` -> 0.
4. Outside the union of UC + ZA polygons.
5. Every absence date inside `phase1.fire_season_months`.

Runs via `make audit-samples`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree

from src.config.sampling import Phase1Config
from src.data.aoi_loader import aoi_specs_from_yaml, load_aoi_layers
from src.utils.logging import get_logger

logger = get_logger(__name__)

CNUC_DEFAULT_SHP = (
    "data/raw/cnuc/shapefiles/cnuc_2026_03_atualizado/" "cnuc_2026_03_atualizado.shp"
)


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _check_no_missing(df: pd.DataFrame) -> list[str]:
    failures: list[str] = []
    nulls = {col: int(v) for col, v in df.isna().sum().items() if int(v)}
    if nulls:
        failures.append(f"Null values found: {nulls}")
    return failures


def _inside_mask_count(df: pd.DataFrame, mask_path: Path) -> int:
    mask = gpd.read_file(mask_path)
    points = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    ).to_crs(mask.crs)
    return len(gpd.sjoin(points, mask[["geometry"]], predicate="within", how="inner"))


def _inside_holdout_count(df: pd.DataFrame, cfg: Phase1Config) -> int:
    payload = _load_yaml(cfg.config_path)
    aoi_specs = aoi_specs_from_yaml(payload)
    cnuc_shp = cfg.root / CNUC_DEFAULT_SHP
    aois = load_aoi_layers(
        aoi_specs,
        cnuc_shp_path=cnuc_shp,
        raw_dir=cfg.root / "data" / "raw",
        target_crs=cfg.target_crs,
    )
    points = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    ).to_crs(cfg.target_crs)
    return len(
        gpd.sjoin(
            points,
            aois.combined[["aoi_id", "geometry"]].to_crs(cfg.target_crs),
            predicate="within",
            how="inner",
        )
    )


def _collision_count(df: pd.DataFrame, metric_crs: str, buffer_km: float) -> int:
    positives = df[df["label"] == 1].copy()
    negatives = df[df["label"] == 0].copy()
    if positives.empty or negatives.empty:
        return 0
    pos_gdf = gpd.GeoDataFrame(
        positives,
        geometry=gpd.points_from_xy(positives["lon"], positives["lat"]),
        crs="EPSG:4326",
    ).to_crs(metric_crs)
    neg_gdf = gpd.GeoDataFrame(
        negatives,
        geometry=gpd.points_from_xy(negatives["lon"], negatives["lat"]),
        crs="EPSG:4326",
    ).to_crs(metric_crs)
    collisions = 0
    buffer_m = float(buffer_km) * 1_000.0
    for date, pos_group in pos_gdf.groupby(
        pd.to_datetime(pos_gdf["date"]).dt.normalize()
    ):
        neg_group = neg_gdf[
            pd.to_datetime(neg_gdf["date"]).dt.normalize() == pd.Timestamp(date)
        ]
        if neg_group.empty:
            continue
        pos_coords = np.column_stack(
            [pos_group.geometry.x.to_numpy(), pos_group.geometry.y.to_numpy()]
        )
        neg_coords = np.column_stack(
            [neg_group.geometry.x.to_numpy(), neg_group.geometry.y.to_numpy()]
        )
        tree = cKDTree(pos_coords)
        distances, _indices = tree.query(neg_coords, distance_upper_bound=buffer_m)
        collisions += int(np.isfinite(distances).sum())
    return collisions


def audit_samples(cfg: Phase1Config) -> dict[str, Any]:
    if not cfg.samples_path.exists():
        raise FileNotFoundError(f"Missing samples parquet: {cfg.samples_path}")
    df = pd.read_parquet(cfg.samples_path)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    failures: list[str] = []
    failures.extend(_check_no_missing(df))

    start = pd.Timestamp(cfg.study_start)
    end = pd.Timestamp(cfg.study_end)
    outside_period = int(((df["date"] < start) | (df["date"] > end)).sum())
    if outside_period:
        failures.append(f"Rows outside study period: {outside_period}")

    duplicate_count = int(df.duplicated(subset=["date", "lat", "lon"]).sum())
    if duplicate_count:
        failures.append(f"Duplicate (date, lat, lon): {duplicate_count}")

    labels = sorted(df["label"].dropna().astype(int).unique().tolist())
    if labels != [0, 1]:
        failures.append(f"Expected labels [0, 1], found {labels}")

    positives = int((df["label"] == 1).sum())
    negatives = int((df["label"] == 0).sum())
    expected_negatives = positives * cfg.ratio
    if negatives != expected_negatives:
        failures.append(
            f"Class ratio mismatch: positives={positives}, negatives={negatives}, "
            f"expected_negatives={expected_negatives}"
        )

    inside_mask_count = _inside_mask_count(df, cfg.mask_path)
    if inside_mask_count != len(df):
        failures.append(f"Outside Cerrado-MG: {len(df) - inside_mask_count}")

    # Constraint 5: absences inside fire-season months.
    season = set(int(m) for m in cfg.fire_season_months)
    absence_months = pd.to_datetime(df.loc[df["label"] == 0, "date"]).dt.month.tolist()
    out_of_season = sum(1 for m in absence_months if int(m) not in season)
    if out_of_season:
        failures.append(
            f"Absences outside fire_season_months {sorted(season)}: {out_of_season}"
        )

    # Constraint 2: landcover and year fallback.
    if "landcover_class" in df.columns:
        excluded = set(int(c) for c in cfg.landcover_exclude_classes)
        bad_lc = int(df.loc[df["label"] == 0, "landcover_class"].isin(excluded).sum())
        if bad_lc:
            failures.append(f"Absences in excluded landcover classes: {bad_lc}")
        if "landcover_year_used" in df.columns:
            absence_rows = df[df["label"] == 0]
            expected_year = pd.to_datetime(absence_rows["date"]).dt.year.clip(
                upper=cfg.landcover_latest_band_year
            )
            mismatch = int(
                (absence_rows["landcover_year_used"].astype(int) != expected_year).sum()
            )
            if mismatch:
                failures.append(
                    f"Absences with landcover_year_used != min(year, latest_band_year): {mismatch}"
                )

    # Constraint 3: same-day positive-negative collisions.
    collision_count = _collision_count(df, cfg.metric_crs, cfg.buffer_km)
    if collision_count:
        failures.append(
            f"Same-day collisions within {cfg.buffer_km} km: {collision_count}"
        )

    # Constraint 4: AOI hold-out for absences.
    absences_df = df[df["label"] == 0]
    inside_holdout = (
        _inside_holdout_count(absences_df, cfg) if not absences_df.empty else 0
    )
    if inside_holdout:
        failures.append(f"Absences inside AOI hold-out (UC + ZA): {inside_holdout}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "samples_path": str(cfg.samples_path),
        "rows": int(len(df)),
        "positives": positives,
        "negatives": negatives,
        "configured_ratio": cfg.ratio,
        "buffer_km": cfg.buffer_km,
        "fire_season_months": sorted(season),
        "inside_mask_count": int(inside_mask_count),
        "duplicate_date_lat_lon": duplicate_count,
        "out_of_season_absences": int(out_of_season),
        "same_day_collision_count": collision_count,
        "absences_inside_aoi_holdout": int(inside_holdout),
        "passed": not failures,
        "failures": failures,
    }
    cfg.samples_audit_report.parent.mkdir(parents=True, exist_ok=True)
    cfg.samples_audit_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if failures:
        raise AssertionError("; ".join(failures))
    logger.info("passed; wrote %s", cfg.samples_audit_report)
    return report


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit Phase 1b spatiotemporal samples (5-constraint contract)."
    )
    parser.add_argument("--config", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        audit_samples(Phase1Config.from_yaml(args.config))
    except Exception as exc:
        logger.exception("audit_samples failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
