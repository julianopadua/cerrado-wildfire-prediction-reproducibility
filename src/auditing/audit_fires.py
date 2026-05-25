# src/auditing/audit_fires.py
"""Forecast and audit Phase 1 positive-fire intake from BDQueimadas."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from src.config.sampling import Phase1Config, normalize_token
from src.utils.logging import get_logger

logger = get_logger(__name__)

CSV_USECOLS = ["lat", "lon", "data_pas", "estado", "bioma"]
CHUNK_SIZE = 200_000
YEAR_RE = re.compile(r"(\d{4})")


def _file_year(path: Path) -> int | None:
    match = YEAR_RE.search(path.name)
    return int(match.group(1)) if match else None


def _empty_year_stats() -> dict[str, Any]:
    return {
        "raw_rows": 0,
        "prefiltered_rows": 0,
        "date_min": None,
        "date_max": None,
        "lat_min": None,
        "lat_max": None,
        "lon_min": None,
        "lon_max": None,
    }


def _update_range(
    stats: dict[str, Any], key_min: str, key_max: str, series: pd.Series
) -> None:
    non_null = series.dropna()
    if non_null.empty:
        return
    value_min = non_null.min()
    value_max = non_null.max()
    stats[key_min] = (
        value_min if stats[key_min] is None else min(stats[key_min], value_min)
    )
    stats[key_max] = (
        value_max if stats[key_max] is None else max(stats[key_max], value_max)
    )


def _prepare_prefiltered(chunk: pd.DataFrame, cfg: Phase1Config) -> pd.DataFrame:
    chunk = chunk.rename(columns={col: col.strip() for col in chunk.columns}).copy()
    bioma = chunk["bioma"].map(normalize_token)
    estado = chunk["estado"].map(normalize_token)
    mask = (bioma == cfg.normalized_bioma_filter) & estado.isin(
        cfg.normalized_estado_filter
    )
    out = chunk.loc[mask, ["data_pas", "lat", "lon"]].copy()
    if out.empty:
        return pd.DataFrame(columns=["date", "lat", "lon", "year"])
    out["date"] = pd.to_datetime(
        out["data_pas"].astype("string").str.strip(), errors="coerce"
    ).dt.normalize()
    out["lat"] = pd.to_numeric(out["lat"].astype("string").str.strip(), errors="coerce")
    out["lon"] = pd.to_numeric(out["lon"].astype("string").str.strip(), errors="coerce")
    out = out.dropna(subset=["date", "lat", "lon"])
    start = pd.Timestamp(cfg.study_start)
    end = pd.Timestamp(cfg.study_end)
    out = out[(out["date"] >= start) & (out["date"] <= end)]
    if out.empty:
        return pd.DataFrame(columns=["date", "lat", "lon", "year"])
    out["year"] = out["date"].dt.year.astype(int)
    return out[["date", "lat", "lon", "year"]]


def _stratified_cap(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    groups = [(year, group) for year, group in df.groupby("year")]
    total = len(df)
    frames: list[pd.DataFrame] = []
    remaining = max_rows
    for index, (_year, group) in enumerate(groups):
        if index == len(groups) - 1:
            n = remaining
        else:
            n = max(1, int(round(max_rows * len(group) / total)))
            n = min(n, len(group), remaining)
        if n <= 0:
            continue
        sampled_idx = rng.choice(group.index.to_numpy(), size=n, replace=False)
        frames.append(group.loc[sampled_idx])
        remaining -= n
    return pd.concat(frames, ignore_index=True)


def scan_raw_csvs(
    cfg: Phase1Config,
    *,
    sample_frac: float,
    max_sample_rows: int,
) -> tuple[dict[int, dict[str, Any]], pd.DataFrame]:
    rng = np.random.default_rng(cfg.rng_seed)
    per_year: dict[int, dict[str, Any]] = defaultdict(_empty_year_stats)
    samples: list[pd.DataFrame] = []

    for path in cfg.csv_paths():
        file_year = _file_year(path)
        for chunk in pd.read_csv(
            path, dtype=str, usecols=CSV_USECOLS, chunksize=CHUNK_SIZE
        ):
            if file_year is not None:
                per_year[file_year]["raw_rows"] += len(chunk)
            prepared = _prepare_prefiltered(chunk, cfg)
            if prepared.empty:
                continue
            for year, group in prepared.groupby("year"):
                stats = per_year[int(year)]
                stats["prefiltered_rows"] += len(group)
                _update_range(stats, "date_min", "date_max", group["date"])
                _update_range(stats, "lat_min", "lat_max", group["lat"])
                _update_range(stats, "lon_min", "lon_max", group["lon"])

            take = rng.random(len(prepared)) < sample_frac
            if take.any():
                samples.append(prepared.loc[take])

    sample_df = (
        pd.concat(samples, ignore_index=True)
        if samples
        else pd.DataFrame(columns=["date", "lat", "lon", "year"])
    )
    sample_df = _stratified_cap(sample_df, max_sample_rows, cfg.rng_seed)
    return dict(sorted(per_year.items())), sample_df


def wilson_interval(
    successes: int, n: int, z: float = 1.96
) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    phat = successes / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((phat * (1 - phat) + z**2 / (4 * n)) / n) / denom
    return phat, max(0.0, centre - margin), min(1.0, centre + margin)


def estimate_containment(
    sample_df: pd.DataFrame,
    mask_path: Path,
    *,
    no_spatial: bool = False,
) -> dict[str, Any]:
    if no_spatial or sample_df.empty or not mask_path.exists():
        return {
            "sampled_rows": int(len(sample_df)),
            "inside_rows": int(len(sample_df)),
            "rate": 1.0 if len(sample_df) else 0.0,
            "ci95": [1.0, 1.0] if len(sample_df) else [0.0, 0.0],
            "spatial_sample_used": False,
        }

    mask = gpd.read_file(mask_path)
    points = gpd.GeoDataFrame(
        sample_df.copy(),
        geometry=gpd.points_from_xy(sample_df["lon"], sample_df["lat"]),
        crs="EPSG:4326",
    ).to_crs(mask.crs)
    joined = gpd.sjoin(points, mask[["geometry"]], predicate="within", how="inner")
    rate, lo, hi = wilson_interval(len(joined), len(points))
    return {
        "sampled_rows": int(len(points)),
        "inside_rows": int(len(joined)),
        "rate": rate,
        "ci95": [lo, hi],
        "spatial_sample_used": True,
    }


def _mb(n_bytes: float) -> float:
    return n_bytes / (1024 * 1024)


def project_resources(cfg: Phase1Config, positives: float) -> dict[str, Any]:
    samples = positives * (1 + cfg.ratio)
    positives_memory = _mb(positives * cfg.bytes_per_row_memory)
    positives_disk = _mb(positives * cfg.bytes_per_row_parquet)
    samples_memory = _mb(samples * cfg.bytes_per_row_memory)
    samples_disk = _mb(samples * cfg.bytes_per_row_parquet)
    kdtree_memory = _mb(positives * cfg.bytes_per_kdtree_point)
    candidate_rows = positives * cfg.ratio * cfg.oversampling_factor
    candidate_memory = _mb(candidate_rows * cfg.bytes_per_row_memory)
    peak_sampling = positives_memory + samples_memory + kdtree_memory + candidate_memory
    return {
        "positive_rows": int(round(positives)),
        "sample_rows": int(round(samples)),
        "positive_fires_parquet_mb": positives_disk,
        "positive_fires_memory_mb": positives_memory,
        "spatiotemporal_samples_parquet_mb": samples_disk,
        "spatiotemporal_samples_memory_mb": samples_memory,
        "kdtree_dict_mb": kdtree_memory,
        "candidate_batch_rows": int(round(candidate_rows)),
        "candidate_batch_memory_mb": candidate_memory,
        "peak_sampling_mb": peak_sampling,
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_ready(v) for v in value]
    return value


def build_report(
    cfg: Phase1Config,
    per_year: dict[int, dict[str, Any]],
    containment: dict[str, Any],
    *,
    mode: str,
    actual_positives: int | None,
) -> dict[str, Any]:
    prefiltered_total = sum(stats["prefiltered_rows"] for stats in per_year.values())
    rate = containment["rate"]
    lo, hi = containment["ci95"]
    projected_mean = (
        actual_positives if actual_positives is not None else prefiltered_total * rate
    )
    projected_lo = (
        actual_positives if actual_positives is not None else prefiltered_total * lo
    )
    projected_hi = (
        actual_positives if actual_positives is not None else prefiltered_total * hi
    )
    projected = {
        "mean": project_resources(cfg, projected_mean),
        "ci95_low": project_resources(cfg, projected_lo),
        "ci95_high": project_resources(cfg, projected_hi),
    }
    warnings: list[str] = []
    if projected["mean"]["peak_sampling_mb"] > cfg.peak_memory_warn_mb:
        warnings.append(
            "Projected peak sampling memory exceeds "
            f"{cfg.peak_memory_warn_mb:g} MB: {projected['mean']['peak_sampling_mb']:.2f} MB"
        )
    if projected["mean"]["positive_rows"] < cfg.min_positives_warn:
        warnings.append(
            f"Projected positives below warning threshold {cfg.min_positives_warn}: "
            f"{projected['mean']['positive_rows']}"
        )

    return _json_ready(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "csv_glob": cfg.csv_glob,
            "study_period": {"start": cfg.study_start, "end": cfg.study_end},
            "text_filters": {
                "bioma": cfg.bioma_filter,
                "estado": list(cfg.estado_filter),
            },
            "raw_scan": {
                "per_year": per_year,
                "raw_rows_total": sum(stats["raw_rows"] for stats in per_year.values()),
                "prefiltered_rows_total": int(prefiltered_total),
            },
            "containment": containment,
            "actual": (
                {"positive_rows": actual_positives}
                if actual_positives is not None
                else None
            ),
            "resource_constants": {
                "bytes_per_row_memory": cfg.bytes_per_row_memory,
                "bytes_per_row_parquet": cfg.bytes_per_row_parquet,
                "bytes_per_kdtree_point": cfg.bytes_per_kdtree_point,
            },
            "projected": projected,
            "warnings": warnings,
        }
    )


def write_report(report: dict[str, Any], output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("wrote %s", output)
    return output


def print_summary(report: dict[str, Any]) -> None:
    raw_scan = report["raw_scan"]
    logger.info("per-year raw and text-prefiltered rows")
    for year, stats in raw_scan["per_year"].items():
        raw = stats["raw_rows"]
        pref = stats["prefiltered_rows"]
        pct = (pref / raw * 100.0) if raw else 0.0
        logger.info(
            "  %s: raw=%s prefiltered=%s retained=%.2f%%",
            year,
            f"{raw:,}",
            f"{pref:,}",
            pct,
        )
    mean = report["projected"]["mean"]
    logger.info(
        "projected positives=%s; projected samples=%s; peak_sampling_mb=%.2f",
        f"{mean['positive_rows']:,}",
        f"{mean['sample_rows']:,}",
        mean["peak_sampling_mb"],
    )
    for warning in report["warnings"]:
        logger.warning("%s", warning)


def run(
    cfg: Phase1Config,
    *,
    sample_frac: float | None = None,
    max_sample_rows: int | None = None,
    no_spatial: bool = False,
    output: Path | None = None,
) -> Path:
    resolved_sample_frac = cfg.audit_sample_frac if sample_frac is None else sample_frac
    resolved_max_sample_rows = (
        cfg.audit_max_sample_rows if max_sample_rows is None else max_sample_rows
    )
    per_year, sample_df = scan_raw_csvs(
        cfg,
        sample_frac=resolved_sample_frac,
        max_sample_rows=resolved_max_sample_rows,
    )
    actual_positives: int | None = None
    mode = "preflight"
    if cfg.positives_path.exists():
        actual_positives = int(len(pd.read_parquet(cfg.positives_path)))
        mode = "post-fetch"
        containment = {
            "sampled_rows": int(len(sample_df)),
            "inside_rows": int(len(sample_df)),
            "rate": 1.0,
            "ci95": [1.0, 1.0],
            "spatial_sample_used": False,
        }
    else:
        containment = estimate_containment(
            sample_df, cfg.mask_path, no_spatial=no_spatial
        )

    report = build_report(
        cfg, per_year, containment, mode=mode, actual_positives=actual_positives
    )
    print_summary(report)
    return write_report(report, output or cfg.fires_audit_output)


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Forecast Phase 1 positive-fire intake."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--sample-frac", type=float, default=None)
    parser.add_argument("--max-sample-rows", type=int, default=None)
    parser.add_argument("--no-spatial", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        run(
            Phase1Config.from_yaml(args.config),
            sample_frac=args.sample_frac,
            max_sample_rows=args.max_sample_rows,
            no_spatial=args.no_spatial,
            output=args.output,
        )
    except Exception as exc:
        logger.exception("audit_fires failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
