# src/auditing/audit_gee_samples.py
"""Raw GEE parquet audit before preprocessing.

For Stage 2, compares atmospheric extraction rows to surface extraction on
`sample_id`. For Stage 3, compares atmospheric rows, surface rows, and static spatial
rows together, then cross-checks processed Stage 1 and Stage 2 parquets when present.
Reports compact counts only (no sample-id lists): band missingness, join gaps, and
calendar-day summaries for incomplete rows.

The Stage 1 GEE parquet uses `covariate_date` as the calendar day (`date`
accepted). Does not require `data/processed/stage*.parquet`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from src.preprocessing.ablation_builder import (
    ERA5_BANDS,
    SURFACE_FEATURE_COLS,
    TOPOGRAPHY_FEATURE_COLS,
    derive_stage2_features,
    derive_stage3_features,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

_ERA5_DAY_COLUMN_PRIORITY = ("date", "covariate_date")
SURFACE_AGE_COLS = tuple(f"{band}_age_days" for band in SURFACE_FEATURE_COLS)


def _era5_calendar_day_column(era5: pd.DataFrame) -> str | None:
    for name in _ERA5_DAY_COLUMN_PRIORITY:
        if name in era5.columns:
            return name
    return None


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "Makefile").exists() and (parent / "config" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def merged_stage_payload(root: Path, stage_config_path: Path) -> dict:
    """Merge global config with a stage YAML (same rules as `ablation_builder.main`)."""
    base_payload = _load_yaml(root / "config" / "config.yaml")
    stage_payload = _load_yaml(stage_config_path)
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
    return payload


def _stage_number_from_config(stage_config_path: Path, payload: dict) -> int:
    stage_name = str((payload.get("stage") or {}).get("name", "")).lower()
    config_name = stage_config_path.stem.lower()
    if "stage3" in stage_name or "stage3" in config_name:
        return 3
    if "stage2" in stage_name or "stage2" in config_name:
        return 2
    raise ValueError(
        "audit_gee_samples only supports Stage 2 and Stage 3 configs. "
        f"Received {stage_config_path} with stage.name={stage_name!r}."
    )


def _resolve_paths(root: Path, payload: dict, *, target: str) -> dict[str, Path | None]:
    if target == "train":
        stage1 = payload.get("stage1") or {}
        stage2 = payload.get("stage2") or {}
        stage3 = payload.get("stage3") or {}
        era5_path = root / stage1.get(
            "output_path", "data/raw/gee/stage1/era5_land_samples.parquet"
        )
        surface_path = root / stage2.get(
            "output_path", "data/raw/gee/stage2/surface_samples.parquet"
        )
        topography_path = root / stage3.get(
            "output_path", "data/raw/gee/stage3/topography_samples.parquet"
        )
        stage1_processed = root / stage1.get(
            "processed_path", "data/processed/stage1.parquet"
        )
        stage2_processed = root / stage2.get(
            "processed_path", "data/processed/stage2.parquet"
        )
        return {
            "era5": era5_path,
            "surface": surface_path,
            "topography": topography_path,
            "stage1_processed": stage1_processed,
            "stage2_processed": stage2_processed,
        }

    aoi = payload.get("aoi_test") or {}
    era5_path = root / aoi.get(
        "stage1_extracted_path",
        "data/raw/gee/stage1_aoi_test/era5_land_samples.parquet",
    )
    surface_path = root / aoi.get(
        "stage2_extracted_path",
        "data/raw/gee/stage2_aoi_test/surface_samples.parquet",
    )
    topography_path = root / aoi.get(
        "stage3_extracted_path",
        "data/raw/gee/stage3_aoi_test/topography_samples.parquet",
    )
    stage1_processed = root / aoi.get(
        "stage1_processed_path", "data/processed/stage1_aoi_test.parquet"
    )
    stage2_processed = root / aoi.get(
        "stage2_processed_path", "data/processed/stage2_aoi_test.parquet"
    )
    return {
        "era5": era5_path,
        "surface": surface_path,
        "topography": topography_path,
        "stage1_processed": stage1_processed,
        "stage2_processed": stage2_processed,
    }


def _gap_days_summary(
    calendar_days: pd.Series,
    incomplete_frame: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...] = SURFACE_FEATURE_COLS,
    max_listed: int,
) -> dict:
    """Aggregate incomplete rows by ISO calendar day (counts only)."""
    day_str = pd.to_datetime(calendar_days, utc=True, errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    work = incomplete_frame.copy()
    work["_calendar_day"] = day_str
    for band in feature_cols:
        work[f"_miss_{band}"] = work[band].isna()

    agg_kw = {"incomplete_rows": ("sample_id", "count")}
    for band in feature_cols:
        agg_kw[f"missing_{band}"] = (f"_miss_{band}", "sum")

    by_day = work.groupby("_calendar_day", dropna=False).agg(**agg_kw).reset_index()
    by_day = by_day.rename(columns={"_calendar_day": "calendar_day"})
    by_day = by_day.sort_values("incomplete_rows", ascending=False)

    distinct = int(by_day.shape[0])
    top = []
    for _, row in by_day.head(max_listed).iterrows():
        top.append(
            {
                "calendar_day": str(row["calendar_day"]),
                "incomplete_rows": int(row["incomplete_rows"]),
                **{
                    f"missing_{band}": int(row[f"missing_{band}"])
                    for band in feature_cols
                },
            }
        )

    return {
        "distinct_calendar_days_with_any_incomplete_row": distinct,
        "unparsable_calendar_day_rows": int(day_str.isna().sum()),
        "top_calendar_days_by_incomplete_row_count": top,
    }


def _top_missing_days_by_variable(
    calendar_days: pd.Series,
    frame: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...] = SURFACE_FEATURE_COLS,
    max_listed: int,
) -> dict:
    """Aggregate top calendar days separately for each missing surface band."""
    day_str = pd.to_datetime(calendar_days, utc=True, errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    out = {}
    for band in feature_cols:
        work = pd.DataFrame(
            {
                "calendar_day": day_str,
                "missing": frame[band].isna(),
            }
        )
        by_day = (
            work[work["missing"]]
            .groupby("calendar_day", dropna=False)
            .size()
            .reset_index(name="missing_rows")
            .sort_values("missing_rows", ascending=False)
        )
        out[band] = [
            {
                "calendar_day": str(row["calendar_day"]),
                "missing_rows": int(row["missing_rows"]),
            }
            for _, row in by_day.head(max_listed).iterrows()
        ]
    return out


def _age_diagnostic_summary(frame: pd.DataFrame) -> dict:
    """Summarize age diagnostic columns without making them model requirements."""
    out = {}
    for band in SURFACE_FEATURE_COLS:
        age_col = f"{band}_age_days"
        if age_col not in frame.columns:
            out[age_col] = {
                "present": False,
                "valid_model_band_rows": int(frame[band].notna().sum()),
                "missing_age_rows_with_valid_model_band": None,
            }
            continue
        valid = frame[band].notna()
        ages = pd.to_numeric(frame.loc[valid, age_col], errors="coerce")
        ages_with_values = ages.dropna()
        fallback_ages = ages_with_values[ages_with_values > 0]
        out[age_col] = {
            "present": True,
            "valid_model_band_rows": int(valid.sum()),
            "age_values": int(len(ages_with_values)),
            "missing_age_rows_with_valid_model_band": int(ages.isna().sum()),
            "target_day": int((ages_with_values == 0).sum()),
            "fallback": int(len(fallback_ages)),
            "max": None if ages_with_values.empty else int(ages_with_values.max()),
            "mean": None if ages_with_values.empty else float(ages_with_values.mean()),
        }
    return out


def audit_stage2_raw_gee(
    *,
    root: Path,
    era5_path: Path,
    surface_path: Path,
    stage1_processed_path: Path | None,
    target: str,
    max_calendar_days_listed: int,
) -> dict:
    failures: list[str] = []

    if not era5_path.exists():
        failures.append(f"Missing atmospheric parquet: {era5_path}")
        return {
            "target": target,
            "passed": False,
            "failures": failures,
            "atmospheric_path": str(era5_path),
            "surface_path": str(surface_path),
        }

    if not surface_path.exists():
        failures.append(f"Missing surface parquet: {surface_path}")
        return {
            "target": target,
            "passed": False,
            "failures": failures,
            "atmospheric_path": str(era5_path),
            "surface_path": str(surface_path),
        }

    era5 = pd.read_parquet(era5_path)
    surface = pd.read_parquet(surface_path)

    missing_era5_cols = [c for c in ("sample_id", *ERA5_BANDS) if c not in era5.columns]
    if missing_era5_cols:
        failures.append(f"Atmospheric parquet missing columns: {missing_era5_cols}")
    day_col = _era5_calendar_day_column(era5)
    if day_col is None:
        failures.append(
            "Atmospheric parquet needs a calendar-day column named `date` or "
            "`covariate_date` (Stage 1 extractor writes `covariate_date`)."
        )

    if "sample_id" not in surface.columns:
        failures.append("Surface parquet missing `sample_id`.")

    missing_surface_cols = [c for c in SURFACE_FEATURE_COLS if c not in surface.columns]
    if missing_surface_cols:
        failures.append(f"Surface parquet missing bands: {missing_surface_cols}")

    report: dict = {
        "target": target,
        "passed": False,
        "failures": list(failures),
        "atmospheric_path": str(era5_path.resolve()),
        "surface_path": str(surface_path.resolve()),
        "era5_calendar_day_column": day_col,
        "preprocess_note": (
            "`make preprocess STAGE=2` merges surface bands onto "
            "`data/processed/stage1.parquet` by `sample_id`. Raw ERA5 rows with null "
            "bands are dropped during Stage 1 assembly and never reach that parquet."
        ),
    }

    if failures:
        return report

    era5_band_nulls = {
        band: int(era5[band].isna().sum())
        for band in ERA5_BANDS
        if band in era5.columns
    }
    era5_any_null_rows = int(era5[list(ERA5_BANDS)].isna().any(axis=1).sum())

    report["stage1_raw_era5_missingness"] = {
        "rows": int(len(era5)),
        "rows_with_any_null_era5_band": era5_any_null_rows,
        "per_band_null_counts": era5_band_nulls,
    }

    era5_dupes = int(era5.duplicated(subset=["sample_id"]).sum())
    surface_dupes = int(surface.duplicated(subset=["sample_id"]).sum())

    try:
        surface_prep = derive_stage2_features(surface)
    except Exception as exc:
        failures.append(f"Surface feature validation failed: {exc}")
        report["failures"] = failures
        return report

    age_cols_present = [col for col in SURFACE_AGE_COLS if col in surface.columns]
    surface_dedup = surface_prep[
        list(SURFACE_FEATURE_COLS) + age_cols_present + ["sample_id"]
    ].drop_duplicates(subset=["sample_id"], keep="last")

    ids_era5 = set(int(x) for x in era5["sample_id"].tolist())
    ids_surface = set(int(x) for x in surface_dedup["sample_id"].tolist())
    n_era5_without_surface = len(ids_era5 - ids_surface)
    n_surface_orphans = len(ids_surface - ids_era5)

    merged = era5.merge(surface_dedup, on="sample_id", how="left")
    incomplete_mask = merged[list(SURFACE_FEATURE_COLS)].isna().any(axis=1)
    n_incomplete_after_join = int(incomplete_mask.sum())

    per_band_null_after_join = {
        band: int(merged[band].isna().sum()) for band in SURFACE_FEATURE_COLS
    }

    report["surface_vs_raw_era5_extract"] = {
        "era5_rows": int(len(era5)),
        "surface_rows_before_dedup": int(len(surface)),
        "era5_duplicate_sample_id_rows": era5_dupes,
        "surface_duplicate_sample_id_rows_before_dedup": surface_dupes,
        "era5_unique_sample_ids": len(ids_era5),
        "surface_unique_sample_ids_after_dedup": len(ids_surface),
        "count_era5_sample_ids_without_any_surface_row": n_era5_without_surface,
        "count_surface_sample_ids_not_in_era5": n_surface_orphans,
        "era5_rows_with_incomplete_surface_after_left_join": n_incomplete_after_join,
        "per_band_null_counts_after_left_join_on_era5_rows": per_band_null_after_join,
        "age_diagnostic_null_counts_after_left_join_on_era5_rows": {
            col: int(merged[col].isna().sum()) if col in merged.columns else None
            for col in SURFACE_AGE_COLS
        },
        "age_diagnostic_summaries_after_left_join_on_era5_rows": _age_diagnostic_summary(
            merged
        ),
    }

    bad_era5 = merged.loc[incomplete_mask].copy()
    report["surface_gap_calendar_days_among_raw_era5_rows"] = _gap_days_summary(
        bad_era5[day_col],
        bad_era5,
        max_listed=max_calendar_days_listed,
    )
    report["top_missing_calendar_days_by_surface_band_among_raw_era5_rows"] = (
        _top_missing_days_by_variable(
            merged[day_col],
            merged,
            max_listed=max_calendar_days_listed,
        )
    )

    stage1_proc_block: dict | None = None
    if stage1_processed_path is not None and stage1_processed_path.exists():
        need_cols = ["sample_id", "date"]
        s1 = pd.read_parquet(stage1_processed_path)
        miss_s1 = [c for c in need_cols if c not in s1.columns]
        complete_surface_ids = set()
        for _, row in surface_dedup.iterrows():
            if not row[list(SURFACE_FEATURE_COLS)].isna().any():
                complete_surface_ids.add(int(row["sample_id"]))

        s1_ids = set(int(x) for x in s1["sample_id"].tolist())
        n_s1_missing_surface = len(s1_ids - complete_surface_ids)

        if miss_s1:
            stage1_proc_block = {
                "stage1_processed_path": str(stage1_processed_path.resolve()),
                "stage1_rows": int(len(s1)),
                "cross_check": {
                    "checked": True,
                    "count_stage1_sample_ids_without_complete_surface_row": n_s1_missing_surface,
                },
                "surface_gap_calendar_days_among_stage1_processed_rows": {
                    "skipped": True,
                    "reason": f"Processed parquet missing columns {miss_s1}; cannot group by label date.",
                },
            }
            if n_s1_missing_surface:
                failures.append(
                    f"Stage 1 processed parquet has {n_s1_missing_surface} sample_id "
                    "values without complete surface bands (blocks preprocess STAGE=2)."
                )
        else:
            s1m = s1[need_cols].merge(surface_dedup, on="sample_id", how="left")
            inc_s1 = s1m[list(SURFACE_FEATURE_COLS)].isna().any(axis=1)
            bad_s1 = s1m.loc[inc_s1].copy()
            gap_days_s1 = _gap_days_summary(
                bad_s1["date"],
                bad_s1,
                max_listed=max_calendar_days_listed,
            )
            stage1_proc_block = {
                "stage1_processed_path": str(stage1_processed_path.resolve()),
                "stage1_rows": int(len(s1)),
                "cross_check": {
                    "checked": True,
                    "count_stage1_sample_ids_without_complete_surface_row": n_s1_missing_surface,
                    "count_stage1_rows_with_incomplete_surface_after_join": int(
                        inc_s1.sum()
                    ),
                    "per_band_null_counts_after_left_join": {
                        band: int(s1m[band].isna().sum())
                        for band in SURFACE_FEATURE_COLS
                    },
                    "age_diagnostic_null_counts_after_left_join": {
                        col: int(s1m[col].isna().sum()) if col in s1m.columns else None
                        for col in SURFACE_AGE_COLS
                    },
                    "age_diagnostic_summaries_after_left_join": _age_diagnostic_summary(
                        s1m
                    ),
                },
                "surface_gap_calendar_days_among_stage1_processed_rows": gap_days_s1,
                "top_missing_calendar_days_by_surface_band_among_stage1_processed_rows": _top_missing_days_by_variable(
                    s1m["date"],
                    s1m,
                    max_listed=max_calendar_days_listed,
                ),
            }
            if n_s1_missing_surface:
                failures.append(
                    f"Stage 1 processed parquet has {n_s1_missing_surface} sample_id "
                    "values without complete surface bands (blocks preprocess STAGE=2)."
                )
    else:
        stage1_proc_block = {
            "skipped": True,
            "reason": (
                f"No file at {stage1_processed_path}; only raw ERA5 versus surface "
                "summaries are reported."
            ),
        }

    report["stage1_processed_alignment"] = stage1_proc_block

    if era5_dupes:
        failures.append(f"Atmospheric parquet duplicate sample_id rows: {era5_dupes}")
    if surface_dupes:
        failures.append(
            f"Surface parquet duplicate sample_id rows before dedup: {surface_dupes}"
        )
    if n_era5_without_surface:
        failures.append(
            f"{n_era5_without_surface} ERA5 sample_id values have no surface row after dedup."
        )
    if n_incomplete_after_join:
        failures.append(
            f"{n_incomplete_after_join} raw ERA5 rows join surface but at least one "
            f"surface band is null among {SURFACE_FEATURE_COLS}."
        )

    report["failures"] = failures
    report["passed"] = not failures
    return report


def audit_stage3_raw_gee(
    *,
    root: Path,
    era5_path: Path,
    surface_path: Path,
    topography_path: Path,
    stage1_processed_path: Path | None,
    stage2_processed_path: Path | None,
    target: str,
    max_calendar_days_listed: int,
) -> dict:
    """Audit Stage 3 raw extraction against Stage 1 and Stage 2 row identity."""
    failures: list[str] = []

    stage2_report = audit_stage2_raw_gee(
        root=root,
        era5_path=era5_path,
        surface_path=surface_path,
        stage1_processed_path=stage1_processed_path,
        target=target,
        max_calendar_days_listed=max_calendar_days_listed,
    )
    if not stage2_report.get("passed"):
        failures.append(
            "Stage 2 prerequisite audit failed; inspect "
            "`stage2_prerequisite_audit.failures` before preprocessing Stage 3."
        )

    report: dict = {
        "target": target,
        "passed": False,
        "failures": list(failures),
        "atmospheric_path": str(era5_path.resolve()),
        "surface_path": str(surface_path.resolve()),
        "topography_path": str(topography_path.resolve()),
        "stage2_prerequisite_audit": stage2_report,
        "preprocess_note": (
            "`make preprocess STAGE=3` merges Stage 3 static spatial bands onto "
            "`data/processed/stage2.parquet` by `sample_id`. This audit checks the "
            "topography parquet against raw Stage 1 ERA5, raw Stage 2 surface, and "
            "processed Stage 1/2 parquets when available."
        ),
    }

    if not era5_path.exists():
        failures.append(f"Missing atmospheric parquet: {era5_path}")
    if not surface_path.exists():
        failures.append(f"Missing surface parquet: {surface_path}")
    if not topography_path.exists():
        failures.append(f"Missing topography parquet: {topography_path}")
    if failures and not topography_path.exists():
        report["failures"] = failures
        return report

    if not era5_path.exists() or not surface_path.exists():
        report["failures"] = failures
        return report

    era5 = pd.read_parquet(era5_path)
    surface = pd.read_parquet(surface_path)
    topography = pd.read_parquet(topography_path)

    missing_era5_cols = [c for c in ("sample_id", *ERA5_BANDS) if c not in era5.columns]
    if missing_era5_cols:
        failures.append(f"Atmospheric parquet missing columns: {missing_era5_cols}")
    day_col = _era5_calendar_day_column(era5)
    if day_col is None:
        failures.append(
            "Atmospheric parquet needs a calendar-day column named `date` or "
            "`covariate_date`."
        )
    if "sample_id" not in surface.columns:
        failures.append("Surface parquet missing `sample_id`.")
    if "sample_id" not in topography.columns:
        failures.append("Topography parquet missing `sample_id`.")
    missing_topography_cols = [
        c for c in TOPOGRAPHY_FEATURE_COLS if c not in topography.columns
    ]
    if missing_topography_cols:
        failures.append(f"Topography parquet missing bands: {missing_topography_cols}")
    if failures:
        report["failures"] = failures
        return report

    try:
        surface_prep = derive_stage2_features(surface)
    except Exception as exc:
        failures.append(f"Surface feature validation failed: {exc}")
        report["failures"] = failures
        return report
    try:
        topography_prep = derive_stage3_features(topography)
    except Exception as exc:
        failures.append(f"Topography feature validation failed: {exc}")
        report["failures"] = failures
        return report

    surface_dedup = surface_prep[["sample_id", *SURFACE_FEATURE_COLS]].drop_duplicates(
        subset=["sample_id"], keep="last"
    )
    topography_dedup = topography_prep[
        ["sample_id", *TOPOGRAPHY_FEATURE_COLS]
    ].drop_duplicates(subset=["sample_id"], keep="last")

    ids_era5 = set(int(x) for x in era5["sample_id"].tolist())
    ids_surface = set(int(x) for x in surface_dedup["sample_id"].tolist())
    ids_topography = set(int(x) for x in topography_dedup["sample_id"].tolist())
    era5_dupes = int(era5.duplicated(subset=["sample_id"]).sum())
    surface_dupes = int(surface.duplicated(subset=["sample_id"]).sum())
    topography_dupes = int(topography.duplicated(subset=["sample_id"]).sum())

    merged_era5 = era5.merge(topography_dedup, on="sample_id", how="left")
    incomplete_topography_on_era5 = (
        merged_era5[list(TOPOGRAPHY_FEATURE_COLS)].isna().any(axis=1)
    )

    report["topography_vs_raw_era5_extract"] = {
        "era5_rows": int(len(era5)),
        "topography_rows_before_dedup": int(len(topography)),
        "era5_duplicate_sample_id_rows": era5_dupes,
        "topography_duplicate_sample_id_rows_before_dedup": topography_dupes,
        "era5_unique_sample_ids": len(ids_era5),
        "topography_unique_sample_ids_after_dedup": len(ids_topography),
        "count_era5_sample_ids_without_any_topography_row": len(
            ids_era5 - ids_topography
        ),
        "count_topography_sample_ids_not_in_era5": len(ids_topography - ids_era5),
        "era5_rows_with_incomplete_topography_after_left_join": int(
            incomplete_topography_on_era5.sum()
        ),
        "per_band_null_counts_after_left_join_on_era5_rows": {
            band: int(merged_era5[band].isna().sum())
            for band in TOPOGRAPHY_FEATURE_COLS
        },
    }

    bad_era5 = merged_era5.loc[incomplete_topography_on_era5].copy()
    report["topography_gap_calendar_days_among_raw_era5_rows"] = _gap_days_summary(
        bad_era5[day_col],
        bad_era5,
        feature_cols=TOPOGRAPHY_FEATURE_COLS,
        max_listed=max_calendar_days_listed,
    )
    report["top_missing_calendar_days_by_topography_band_among_raw_era5_rows"] = (
        _top_missing_days_by_variable(
            merged_era5[day_col],
            merged_era5,
            feature_cols=TOPOGRAPHY_FEATURE_COLS,
            max_listed=max_calendar_days_listed,
        )
    )

    complete_surface = surface_dedup[
        ~surface_dedup[list(SURFACE_FEATURE_COLS)].isna().any(axis=1)
    ]
    complete_surface_ids = set(int(x) for x in complete_surface["sample_id"].tolist())
    surface_topography = complete_surface[["sample_id"]].merge(
        topography_dedup, on="sample_id", how="left"
    )
    incomplete_topography_on_surface = (
        surface_topography[list(TOPOGRAPHY_FEATURE_COLS)].isna().any(axis=1)
    )
    report["topography_vs_complete_stage2_surface_extract"] = {
        "surface_rows_before_dedup": int(len(surface)),
        "surface_duplicate_sample_id_rows_before_dedup": surface_dupes,
        "surface_unique_sample_ids_after_dedup": len(ids_surface),
        "complete_surface_unique_sample_ids": len(complete_surface_ids),
        "count_complete_surface_sample_ids_without_complete_topography_row": int(
            incomplete_topography_on_surface.sum()
        ),
        "count_topography_sample_ids_not_in_surface": len(ids_topography - ids_surface),
        "per_band_null_counts_after_left_join_on_complete_surface_rows": {
            band: int(surface_topography[band].isna().sum())
            for band in TOPOGRAPHY_FEATURE_COLS
        },
    }

    def processed_alignment(path: Path | None, label: str) -> dict:
        if path is None or not path.exists():
            return {
                "skipped": True,
                "reason": f"No file at {path}; raw extraction summaries are reported.",
            }
        processed = pd.read_parquet(path)
        need_cols = ["sample_id", "date"]
        missing_cols = [col for col in need_cols if col not in processed.columns]
        if "sample_id" in missing_cols:
            return {
                f"{label}_processed_path": str(path.resolve()),
                f"{label}_rows": int(len(processed)),
                "cross_check": {
                    "checked": False,
                    "reason": "Processed parquet missing `sample_id`; cannot join topography.",
                },
                "topography_gap_calendar_days_among_processed_rows": {
                    "skipped": True,
                    "reason": f"Processed parquet missing columns {missing_cols}.",
                },
            }
        if missing_cols:
            joined = processed[["sample_id"]].merge(
                topography_dedup, on="sample_id", how="left"
            )
            incomplete = joined[list(TOPOGRAPHY_FEATURE_COLS)].isna().any(axis=1)
            return {
                f"{label}_processed_path": str(path.resolve()),
                f"{label}_rows": int(len(processed)),
                "cross_check": {
                    "checked": True,
                    "count_processed_rows_with_incomplete_topography_after_join": int(
                        incomplete.sum()
                    ),
                    "per_band_null_counts_after_left_join": {
                        band: int(joined[band].isna().sum())
                        for band in TOPOGRAPHY_FEATURE_COLS
                    },
                },
                "topography_gap_calendar_days_among_processed_rows": {
                    "skipped": True,
                    "reason": f"Processed parquet missing columns {missing_cols}; cannot group by label date.",
                },
            }

        joined = processed[need_cols].merge(
            topography_dedup, on="sample_id", how="left"
        )
        incomplete = joined[list(TOPOGRAPHY_FEATURE_COLS)].isna().any(axis=1)
        bad = joined.loc[incomplete].copy()
        return {
            f"{label}_processed_path": str(path.resolve()),
            f"{label}_rows": int(len(processed)),
            "cross_check": {
                "checked": True,
                "count_processed_rows_with_incomplete_topography_after_join": int(
                    incomplete.sum()
                ),
                "per_band_null_counts_after_left_join": {
                    band: int(joined[band].isna().sum())
                    for band in TOPOGRAPHY_FEATURE_COLS
                },
            },
            "topography_gap_calendar_days_among_processed_rows": _gap_days_summary(
                bad["date"],
                bad,
                feature_cols=TOPOGRAPHY_FEATURE_COLS,
                max_listed=max_calendar_days_listed,
            ),
            "top_missing_calendar_days_by_topography_band_among_processed_rows": _top_missing_days_by_variable(
                joined["date"],
                joined,
                feature_cols=TOPOGRAPHY_FEATURE_COLS,
                max_listed=max_calendar_days_listed,
            ),
        }

    stage1_alignment = processed_alignment(stage1_processed_path, "stage1")
    stage2_alignment = processed_alignment(stage2_processed_path, "stage2")
    report["stage1_processed_topography_alignment"] = stage1_alignment
    report["stage2_processed_topography_alignment"] = stage2_alignment

    if era5_dupes:
        failures.append(f"Atmospheric parquet duplicate sample_id rows: {era5_dupes}")
    if topography_dupes:
        failures.append(
            f"Topography parquet duplicate sample_id rows before dedup: {topography_dupes}"
        )
    if len(ids_era5 - ids_topography):
        failures.append(
            f"{len(ids_era5 - ids_topography)} ERA5 sample_id values have no "
            "topography row after dedup."
        )
    if int(incomplete_topography_on_era5.sum()):
        failures.append(
            f"{int(incomplete_topography_on_era5.sum())} raw ERA5 rows join "
            f"topography but at least one topography band is null among {TOPOGRAPHY_FEATURE_COLS}."
        )
    if int(incomplete_topography_on_surface.sum()):
        failures.append(
            f"{int(incomplete_topography_on_surface.sum())} complete Stage 2 surface "
            "sample_id values lack complete Stage 3 topography."
        )

    for label, block in (
        ("Stage 1 processed", stage1_alignment),
        ("Stage 2 processed", stage2_alignment),
    ):
        cross = block.get("cross_check") if isinstance(block, dict) else None
        if not cross:
            continue
        incomplete = int(
            cross.get("count_processed_rows_with_incomplete_topography_after_join", 0)
        )
        if incomplete:
            failures.append(
                f"{label} parquet has {incomplete} rows without complete Stage 3 "
                "topography bands."
            )

    report["failures"] = failures
    report["passed"] = not failures
    return report


def run_audit(
    *,
    stage_config_path: Path,
    report_dir: Path,
    target: str,
    warn_only: bool,
    max_calendar_days_listed: int,
) -> int:
    root = _project_root()
    payload = merged_stage_payload(root, stage_config_path)
    stage = _stage_number_from_config(stage_config_path, payload)
    paths = _resolve_paths(root, payload, target=target)
    era5_path = paths["era5"]
    surface_path = paths["surface"]
    stage1_processed = paths["stage1_processed"]
    if not isinstance(era5_path, Path) or not isinstance(surface_path, Path):
        raise TypeError(
            "Resolved Stage 1 and Stage 2 paths must be pathlib.Path values."
        )

    if stage == 2:
        report = audit_stage2_raw_gee(
            root=root,
            era5_path=era5_path,
            surface_path=surface_path,
            stage1_processed_path=stage1_processed,
            target=target,
            max_calendar_days_listed=max(1, max_calendar_days_listed),
        )
    else:
        topography_path = paths["topography"]
        stage2_processed = paths["stage2_processed"]
        if not isinstance(topography_path, Path):
            raise TypeError("Resolved Stage 3 path must be a pathlib.Path value.")
        report = audit_stage3_raw_gee(
            root=root,
            era5_path=era5_path,
            surface_path=surface_path,
            topography_path=topography_path,
            stage1_processed_path=stage1_processed,
            stage2_processed_path=stage2_processed,
            target=target,
            max_calendar_days_listed=max(1, max_calendar_days_listed),
        )

    report_dir = report_dir if report_dir.is_absolute() else root / report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"gee_stage{stage}_samples_audit_{target}.json"
    out_path = report_dir / out_name
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("wrote %s", out_path)

    if report.get("passed"):
        return 0
    if warn_only:
        logger.warning("audit_gee_samples failed checks but --warn-only set; exiting 0")
        return 0
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audit raw GEE parquets before preprocessing for Stage 2 or Stage 3."
        )
    )
    parser.add_argument(
        "--stage-config",
        type=Path,
        required=True,
        help="Stage YAML (config/stage2_surface.yaml or config/stage3_topography.yaml).",
    )
    parser.add_argument(
        "--target",
        choices=("train", "aoi_test"),
        default="train",
        help="Train paths from stage blocks; AOI from aoi_test.*_extracted_path.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        required=True,
        help="Directory for JSON output (e.g. reports/audits).",
    )
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="Always exit 0 even when checks fail.",
    )
    parser.add_argument(
        "--max-calendar-days-listed",
        type=int,
        default=60,
        help="Maximum rows in each top_calendar_days_by_incomplete_row_count table.",
    )
    args = parser.parse_args()
    return run_audit(
        stage_config_path=args.stage_config,
        report_dir=args.report_dir,
        target=args.target,
        warn_only=args.warn_only,
        max_calendar_days_listed=args.max_calendar_days_listed,
    )


if __name__ == "__main__":
    raise SystemExit(main())
