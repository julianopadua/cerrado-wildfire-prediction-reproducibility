# src/data/refine_positives.py
"""Five-step refinement pipeline for Phase 1a positive fire targets.

Each step reads its predecessor's parquet, applies one transformation, writes
its own parquet under `data/interim/`, and runs a strict gatekeeper audit
before the next step is allowed to start. The contract is documented in
the public data pipeline contract.

Steps:

- Step 0. Ingest BDQueimadas CSVs, prefilter (bioma / estado / satellite) and
  date, drop nulls, drop exact `(date, lat, lon)` duplicates.
- Step 1. Spatial filter via `cerrado_mg.geojson`.
- Step 2. Dynamic land-cover exclusion via MapBiomas Collection 9 in GEE.
- Step 3. Spatiotemporal merge (`cluster_distance_km`, `cluster_temporal_window_days`).
- Step 4. Fire-season filter on `phase1.fire_season_months`. Writes
  `data/interim/golden_positives.parquet`.

Run via:
    make refine-positives
or one step at a time:
    make refine-positives-step0
    make refine-positives-step1
    ...
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from src.auditing.audit_positive_steps import (
    STEP_NAMES,
    assert_step_passed,
    run_step_audit,
)
from src.config.sampling import Phase1Config, normalize_token
from src.utils.logging import get_logger

logger = get_logger(__name__)

CSV_USECOLS = ["lat", "lon", "data_pas", "estado", "bioma"]
CHUNK_SIZE = 200_000


def _read_step_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing input parquet: {path}. Run the previous step first."
        )
    df = pd.read_parquet(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def _write_step_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("wrote %s (%s rows)", path, f"{len(df):,}")
    return path


def _prepare_chunk(chunk: pd.DataFrame, cfg: Phase1Config) -> pd.DataFrame:
    """Prefilter and normalise one CSV chunk.

    BDQueimadas `focos_br_ref_*.csv` files do not include a satellite column;
    INPE publishes them already restricted to the reference satellite
    (AQUA_M-T). The `bdqueimadas.satellite_filter` config field is therefore
    informational and is enforced at intake by the source itself.
    """
    chunk = chunk.rename(columns={col: col.strip() for col in chunk.columns}).copy()
    missing = sorted(set(CSV_USECOLS) - set(chunk.columns))
    if missing:
        raise KeyError(f"Missing BDQueimadas columns: {missing}")

    bioma = chunk["bioma"].map(normalize_token)
    estado = chunk["estado"].map(normalize_token)
    mask = (bioma == cfg.normalized_bioma_filter) & estado.isin(
        cfg.normalized_estado_filter
    )
    out = chunk.loc[mask, ["data_pas", "lat", "lon", "estado", "bioma"]].copy()
    if out.empty:
        return pd.DataFrame(columns=["date", "lat", "lon", "estado", "bioma"])

    out["date"] = pd.to_datetime(
        out["data_pas"].astype("string").str.strip(), errors="coerce"
    ).dt.normalize()
    out["lat"] = pd.to_numeric(out["lat"].astype("string").str.strip(), errors="coerce")
    out["lon"] = pd.to_numeric(out["lon"].astype("string").str.strip(), errors="coerce")
    out["estado"] = out["estado"].astype("string").str.strip()
    out["bioma"] = out["bioma"].astype("string").str.strip()
    out = out.dropna(subset=["date", "lat", "lon"])

    start = pd.Timestamp(cfg.study_start)
    end = pd.Timestamp(cfg.study_end)
    out = out[(out["date"] >= start) & (out["date"] <= end)]
    return out[["date", "lat", "lon", "estado", "bioma"]]


def step0_ingest(cfg: Phase1Config) -> tuple[pd.DataFrame, int]:
    frames: list[pd.DataFrame] = []
    raw_rows = 0
    for path in cfg.csv_paths():
        logger.info("step0 reading %s", path)
        for chunk in pd.read_csv(
            path, dtype=str, usecols=CSV_USECOLS, chunksize=CHUNK_SIZE
        ):
            raw_rows += len(chunk)
            prepared = _prepare_chunk(chunk, cfg)
            if not prepared.empty:
                frames.append(prepared)
    if not frames:
        raise RuntimeError("No BDQueimadas rows survived text and date filters.")

    fires = pd.concat(frames, ignore_index=True)
    before_dedup = len(fires)
    fires = fires.drop_duplicates(subset=["date", "lat", "lon"]).reset_index(drop=True)
    logger.info(
        "step0 raw=%s prefiltered=%s deduplicated=%s",
        f"{raw_rows:,}",
        f"{before_dedup:,}",
        f"{len(fires):,}",
    )
    return fires, raw_rows


def step1_apply_mask(cfg: Phase1Config, df: pd.DataFrame) -> pd.DataFrame:
    mask = gpd.read_file(cfg.mask_path)
    points = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    ).to_crs(mask.crs)
    joined = gpd.sjoin(points, mask[["geometry"]], predicate="within", how="inner")
    out = pd.DataFrame(
        joined.drop(columns=["geometry", "index_right"], errors="ignore")
    ).reset_index(drop=True)
    logger.info("step1 inside-mask=%s", f"{len(out):,}")
    return out[df.columns.tolist()]


def _initialize_ee(cloud_project: str):
    import ee

    if cloud_project:
        ee.Initialize(project=cloud_project)
    else:
        ee.Initialize()
    return ee


def _effective_band_year(year: int, latest: int) -> int:
    """Cap a fire year to the latest MapBiomas band available."""
    return min(int(year), int(latest))


def _sample_year_via_gee(
    ee_module,
    asset: str,
    band_name: str,
    coords: list[tuple[float, float]],
    *,
    chunk_size: int,
    scale_m: int = 30,
) -> list[int | None]:
    """Sample one MapBiomas band at a list of (lon, lat) points via GEE.

    Returns a list aligned with `coords`. Server-side `sampleRegions` runs in
    chunks of `chunk_size` points to stay under GEE feature/getInfo limits.
    """
    image = ee_module.Image(asset).select(band_name)
    out: list[int | None] = []
    for start in range(0, len(coords), chunk_size):
        batch = coords[start : start + chunk_size]
        features = [
            ee_module.Feature(
                ee_module.Geometry.Point([float(lon), float(lat)]),
                {"_idx": idx},
            )
            for idx, (lon, lat) in enumerate(batch)
        ]
        fc = ee_module.FeatureCollection(features)
        sampled = image.sampleRegions(
            collection=fc,
            scale=scale_m,
            geometries=False,
        )
        info = sampled.getInfo()
        bucket: dict[int, int | None] = {}
        for feature in info.get("features", []):
            props = feature.get("properties", {})
            idx = int(props.get("_idx"))
            value = props.get(band_name)
            bucket[idx] = int(value) if value is not None else None
        for idx in range(len(batch)):
            out.append(bucket.get(idx))
        logger.info(
            "step2 GEE band=%s sampled %s/%s",
            band_name,
            f"{min(start + chunk_size, len(coords)):,}",
            f"{len(coords):,}",
        )
    return out


def step2_apply_landcover(cfg: Phase1Config, df: pd.DataFrame) -> pd.DataFrame:
    """Dynamic MapBiomas Col 9 filter.

    For every point, sample the band whose year matches the fire's calendar
    year (capped at `landcover_latest_band_year`; 2024/2025 fires fall back
    to the 2023 band). Drop points whose class is in
    `landcover_exclude_classes`. The sampled class and the band year used are
    persisted in the output parquet (`landcover_class`, `landcover_year_used`).
    """
    if df.empty:
        out = df.copy().reset_index(drop=True)
        out["landcover_class"] = pd.Series([], dtype="int32")
        out["landcover_year_used"] = pd.Series([], dtype="int32")
        return out

    ee_module = _initialize_ee(cfg.gee_cloud_project)
    asset = cfg.landcover_gee_asset
    prefix = cfg.landcover_band_prefix
    latest = cfg.landcover_latest_band_year
    chunk = cfg.landcover_gee_sample_chunk_size

    base = df.copy().reset_index(drop=True)
    base["_year"] = pd.to_datetime(base["date"]).dt.year.astype(int)
    base["landcover_year_used"] = (
        base["_year"].apply(lambda y: _effective_band_year(y, latest)).astype("int32")
    )

    sampled = pd.Series(index=base.index, dtype="object")
    for band_year in sorted(base["landcover_year_used"].unique()):
        idx = base.index[base["landcover_year_used"] == band_year]
        coords = list(zip(base.loc[idx, "lon"].tolist(), base.loc[idx, "lat"].tolist()))
        band_name = f"{prefix}{int(band_year)}"
        logger.info(
            "step2 querying GEE band=%s for %s point(s)",
            band_name,
            f"{len(coords):,}",
        )
        values = _sample_year_via_gee(
            ee_module,
            asset,
            band_name,
            coords,
            chunk_size=chunk,
        )
        for local_pos, idx_value in enumerate(idx):
            sampled.at[idx_value] = values[local_pos]

    base["landcover_class"] = sampled
    null_count = int(base["landcover_class"].isna().sum())
    if null_count:
        logger.warning(
            "step2 dropping %s point(s) without a MapBiomas class (likely "
            "outside the asset coverage)",
            f"{null_count:,}",
        )
    base = base.dropna(subset=["landcover_class"]).reset_index(drop=True)
    base["landcover_class"] = base["landcover_class"].astype("int32")

    excluded = set(int(c) for c in cfg.landcover_exclude_classes)
    keep_mask = ~base["landcover_class"].isin(excluded)
    kept = base[keep_mask].drop(columns=["_year"]).reset_index(drop=True)
    logger.info(
        "step2 sampled=%s kept=%s dropped=%s (excluded classes=%s)",
        f"{len(base):,}",
        f"{len(kept):,}",
        f"{(len(base) - len(kept)):,}",
        sorted(excluded),
    )
    return kept


def step3_spatiotemporal_merge(cfg: Phase1Config, df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy().reset_index(drop=True)

    sorted_df = df.sort_values(["date", "lat", "lon"]).reset_index(drop=True)
    gdf = gpd.GeoDataFrame(
        sorted_df,
        geometry=gpd.points_from_xy(sorted_df["lon"], sorted_df["lat"]),
        crs="EPSG:4326",
    ).to_crs(cfg.metric_crs)
    coords = np.column_stack([gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy()])
    dates = pd.to_datetime(gdf["date"]).dt.normalize().to_numpy()
    radius_m = cfg.cluster_distance_km * 1000.0
    window_days = cfg.cluster_temporal_window_days
    window_delta = pd.Timedelta(days=window_days).to_numpy()

    n = len(coords)
    keep = np.zeros(n, dtype=bool)
    processed = np.zeros(n, dtype=bool)

    for i in range(n):
        if processed[i]:
            continue
        keep[i] = True
        processed[i] = True
        center = coords[i]
        date_i = dates[i]
        in_window = (~processed) & (np.abs(dates - date_i) <= window_delta)
        if not np.any(in_window):
            continue
        idx_window = np.flatnonzero(in_window)
        diffs = coords[idx_window] - center
        distances = np.sqrt((diffs * diffs).sum(axis=1))
        absorb = idx_window[distances <= radius_m]
        if absorb.size:
            processed[absorb] = True

    kept = sorted_df[keep].reset_index(drop=True)
    logger.info(
        "step3 input=%s kept=%s clusters_dropped=%s",
        f"{n:,}",
        f"{len(kept):,}",
        f"{(n - len(kept)):,}",
    )
    return kept


def step4_filter_season(cfg: Phase1Config, df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy().reset_index(drop=True)
    months = pd.to_datetime(df["date"]).dt.month
    keep = months.isin(cfg.fire_season_months)
    out = df[keep].reset_index(drop=True)
    logger.info(
        "step4 input=%s in-season=%s (months=%s)",
        f"{len(df):,}",
        f"{len(out):,}",
        list(cfg.fire_season_months),
    )
    return out


def run_step(cfg: Phase1Config, step: int) -> pd.DataFrame:
    """Execute a single step, write its parquet, run its audit, return the data."""
    out_path = cfg.step_output(step)

    if step == 0:
        df_post, raw_count = step0_ingest(cfg)
        _write_step_parquet(df_post, out_path)
        run_step_audit(
            cfg,
            step,
            df_post=df_post,
            extra={"raw_text_prefilter_count": raw_count},
        )
        return df_post

    if step == 4:
        # Step 4 has the additional invariant: golden_positives.parquet must
        # match the step-4 output byte-for-byte.
        assert_step_passed(cfg, step - 1)
        df_pre = _read_step_parquet(cfg.step_output(step - 1))
        df_post = step4_filter_season(cfg, df_pre)
        _write_step_parquet(df_post, out_path)
        cfg.golden_positives_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_path, cfg.golden_positives_path)
        logger.info(
            "copied %s -> %s (golden_positives)", out_path, cfg.golden_positives_path
        )
        run_step_audit(
            cfg,
            step,
            df_post=df_post,
            df_pre=df_pre,
            extra={"golden_path": cfg.golden_positives_path},
        )
        return df_post

    assert_step_passed(cfg, step - 1)
    df_pre = _read_step_parquet(cfg.step_output(step - 1))
    if step == 1:
        df_post = step1_apply_mask(cfg, df_pre)
    elif step == 2:
        df_post = step2_apply_landcover(cfg, df_pre)
    elif step == 3:
        df_post = step3_spatiotemporal_merge(cfg, df_pre)
    else:
        raise KeyError(f"Unknown step {step}")
    _write_step_parquet(df_post, out_path)
    run_step_audit(cfg, step, df_post=df_post, df_pre=df_pre)
    return df_post


def run_all(cfg: Phase1Config) -> Path:
    for step in range(5):
        logger.info("=== running step %d (%s) ===", step, STEP_NAMES[step])
        run_step(cfg, step)
    logger.info("refinement complete; golden=%s", cfg.golden_positives_path)
    return cfg.golden_positives_path


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Five-step Phase 1a positives refinement pipeline."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--step",
        type=int,
        choices=[0, 1, 2, 3, 4],
        default=None,
        help="Run a single step. Omit to run all five.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        cfg = Phase1Config.from_yaml(args.config)
        if args.step is None:
            run_all(cfg)
        else:
            run_step(cfg, args.step)
    except Exception as exc:
        logger.exception("refine_positives failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
