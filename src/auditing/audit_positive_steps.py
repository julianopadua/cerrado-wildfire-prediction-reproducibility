# src/auditing/audit_positive_steps.py
"""Strict per-step gatekeeper for the positives refinement pipeline.

One invariant function per step. The orchestrator
(`src.data.refine_positives`) calls these after each transformation, writes the
returned report to `reports/audits/positives_step{N}_<name>.json`, and raises
`AssertionError` on failure - which halts the chain. Step `k+1` will refuse to
start until the JSON for step `k` exists with `"passed": true`.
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
from scipy.spatial import cKDTree

from src.config.sampling import Phase1Config, normalize_token
from src.utils.logging import get_logger

logger = get_logger(__name__)

ESSENTIAL_COLUMNS = ("date", "lat", "lon")
STEP_NAMES = {
    0: "raw",
    1: "cerrado_mg",
    2: "landcover",
    3: "merged",
    4: "in_season",
}


def _empty_report(step: int) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "step": step,
        "step_name": STEP_NAMES[step],
        "input_rows": None,
        "output_rows": None,
        "dropped_rows": None,
        "failures": [],
        "stats": {},
        "passed": False,
    }


def _check_essentials(df: pd.DataFrame, failures: list[str]) -> None:
    for col in ESSENTIAL_COLUMNS:
        if col not in df.columns:
            failures.append(f"Missing essential column: {col}")
            continue
        nulls = int(df[col].isna().sum())
        if nulls:
            failures.append(f"Null values in {col}: {nulls}")


def _check_dates(df: pd.DataFrame, cfg: Phase1Config, failures: list[str]) -> pd.Series:
    dates = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    null_dates = int(dates.isna().sum())
    if null_dates:
        failures.append(f"Unparseable dates: {null_dates}")
    start = pd.Timestamp(cfg.study_start)
    end = pd.Timestamp(cfg.study_end)
    out_of_period = int(((dates < start) | (dates > end)).sum())
    if out_of_period:
        failures.append(f"Rows outside study_period: {out_of_period}")
    return dates


def audit_step0(
    cfg: Phase1Config,
    df_step0: pd.DataFrame,
    raw_text_prefilter_count: int | None = None,
) -> dict[str, Any]:
    report = _empty_report(0)
    report["output_rows"] = int(len(df_step0))
    report["input_rows"] = (
        int(raw_text_prefilter_count)
        if raw_text_prefilter_count is not None
        else int(len(df_step0))
    )
    report["dropped_rows"] = report["input_rows"] - report["output_rows"]
    failures: list[str] = []

    _check_essentials(df_step0, failures)
    if not failures:
        _check_dates(df_step0, cfg, failures)

    if "bioma" in df_step0.columns:
        bad_bioma = int(
            (
                df_step0["bioma"].map(normalize_token) != cfg.normalized_bioma_filter
            ).sum()
        )
        if bad_bioma:
            failures.append(f"Rows with bioma != filter: {bad_bioma}")
    if "estado" in df_step0.columns:
        bad_estado = int(
            (
                ~df_step0["estado"]
                .map(normalize_token)
                .isin(cfg.normalized_estado_filter)
            ).sum()
        )
        if bad_estado:
            failures.append(f"Rows with estado outside filter: {bad_estado}")
    if cfg.satellite_filter and "satellite" in df_step0.columns:
        bad_sat = int(
            (
                ~df_step0["satellite"]
                .map(normalize_token)
                .isin(cfg.normalized_satellite_filter)
            ).sum()
        )
        if bad_sat:
            failures.append(f"Rows with satellite outside filter: {bad_sat}")

    duplicate_keys = int(df_step0.duplicated(subset=list(ESSENTIAL_COLUMNS)).sum())
    if duplicate_keys:
        failures.append(
            f"Exact duplicates on (date, lat, lon) survived dedup: {duplicate_keys}"
        )

    report["stats"] = {
        "duplicate_key_count": duplicate_keys,
        "raw_text_prefilter_count": report["input_rows"],
    }
    report["failures"] = failures
    report["passed"] = not failures
    return report


def audit_step1(
    cfg: Phase1Config,
    df_step1: pd.DataFrame,
    df_pre: pd.DataFrame,
) -> dict[str, Any]:
    report = _empty_report(1)
    report["input_rows"] = int(len(df_pre))
    report["output_rows"] = int(len(df_step1))
    report["dropped_rows"] = report["input_rows"] - report["output_rows"]
    failures: list[str] = []

    _check_essentials(df_step1, failures)
    if report["output_rows"] > report["input_rows"]:
        failures.append(
            f"Step 1 grew row count from {report['input_rows']} to {report['output_rows']}"
        )

    if not df_step1.empty and not failures:
        mask = gpd.read_file(cfg.mask_path)
        points = gpd.GeoDataFrame(
            df_step1.copy(),
            geometry=gpd.points_from_xy(df_step1["lon"], df_step1["lat"]),
            crs="EPSG:4326",
        ).to_crs(mask.crs)
        joined = gpd.sjoin(points, mask[["geometry"]], predicate="within", how="inner")
        outside = report["output_rows"] - len(joined)
        if outside:
            failures.append(f"Rows outside Cerrado-MG mask: {outside}")
        report["stats"]["inside_mask_count"] = int(len(joined))

    report["failures"] = failures
    report["passed"] = not failures
    return report


def audit_step2(
    cfg: Phase1Config,
    df_step2: pd.DataFrame,
    df_pre: pd.DataFrame,
) -> dict[str, Any]:
    """Per-step invariants for the dynamic MapBiomas filter.

    - `landcover_class` and `landcover_year_used` columns exist and are integer.
    - No surviving row has `landcover_class` in `cfg.landcover_exclude_classes`.
    - `landcover_year_used` equals `min(date.year, landcover_latest_band_year)`
      for every surviving row (proves the dynamic year fallback was applied).
    - Row count is monotonically non-increasing relative to step 1.
    """
    report = _empty_report(2)
    report["input_rows"] = int(len(df_pre))
    report["output_rows"] = int(len(df_step2))
    report["dropped_rows"] = report["input_rows"] - report["output_rows"]
    failures: list[str] = []

    for col in ("landcover_class", "landcover_year_used"):
        if col not in df_step2.columns:
            failures.append(f"Missing column: {col}")

    if not failures:
        if not pd.api.types.is_integer_dtype(df_step2["landcover_class"]):
            failures.append(
                "landcover_class must be an integer dtype; got "
                f"{df_step2['landcover_class'].dtype}"
            )
        if not pd.api.types.is_integer_dtype(df_step2["landcover_year_used"]):
            failures.append(
                "landcover_year_used must be an integer dtype; got "
                f"{df_step2['landcover_year_used'].dtype}"
            )

        excluded = set(int(c) for c in cfg.landcover_exclude_classes)
        bad = int(df_step2["landcover_class"].isin(excluded).sum())
        if bad:
            failures.append(
                f"Rows with landcover_class in excluded set {sorted(excluded)}: {bad}"
            )

        latest = int(cfg.landcover_latest_band_year)
        expected_band = pd.to_datetime(df_step2["date"]).dt.year.clip(upper=latest)
        mismatched = int((df_step2["landcover_year_used"] != expected_band).sum())
        if mismatched:
            failures.append(
                f"landcover_year_used disagrees with min(fire_year, {latest}) "
                f"on {mismatched} row(s); dynamic year fallback broken."
            )

        report["stats"]["class_counts"] = {
            int(k): int(v)
            for k, v in df_step2["landcover_class"].value_counts().sort_index().items()
        }
        report["stats"]["band_year_counts"] = {
            int(k): int(v)
            for k, v in df_step2["landcover_year_used"]
            .value_counts()
            .sort_index()
            .items()
        }

    if report["output_rows"] > report["input_rows"]:
        failures.append("Step 2 grew row count")

    report["failures"] = failures
    report["passed"] = not failures
    return report


def audit_step3(
    cfg: Phase1Config,
    df_step3: pd.DataFrame,
    df_pre: pd.DataFrame,
) -> dict[str, Any]:
    report = _empty_report(3)
    report["input_rows"] = int(len(df_pre))
    report["output_rows"] = int(len(df_step3))
    report["dropped_rows"] = report["input_rows"] - report["output_rows"]
    failures: list[str] = []

    if report["output_rows"] > report["input_rows"]:
        failures.append("Step 3 grew row count")

    if not df_step3.empty and not failures:
        gdf = gpd.GeoDataFrame(
            df_step3.copy(),
            geometry=gpd.points_from_xy(df_step3["lon"], df_step3["lat"]),
            crs="EPSG:4326",
        ).to_crs(cfg.metric_crs)
        coords = np.column_stack([gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy()])
        dates = pd.to_datetime(gdf["date"]).dt.normalize().to_numpy()
        radius_m = cfg.cluster_distance_km * 1000.0
        window_days = cfg.cluster_temporal_window_days
        n = len(coords)
        violations = 0
        if n > 1:
            tree = cKDTree(coords)
            pairs = tree.query_pairs(r=radius_m)
            day = pd.Timedelta(days=1)
            for i, j in pairs:
                delta = abs(dates[i] - dates[j])
                if delta <= window_days * day:
                    violations += 1
        if violations:
            failures.append(
                f"Surviving point pairs within {cfg.cluster_distance_km} km AND "
                f"{cfg.cluster_temporal_window_days} days: {violations}"
            )
        report["stats"]["near_pairs_violating_invariant"] = int(violations)

    report["failures"] = failures
    report["passed"] = not failures
    return report


def audit_step4(
    cfg: Phase1Config,
    df_step4: pd.DataFrame,
    df_pre: pd.DataFrame,
    *,
    golden_path: Path | None = None,
) -> dict[str, Any]:
    report = _empty_report(4)
    report["input_rows"] = int(len(df_pre))
    report["output_rows"] = int(len(df_step4))
    report["dropped_rows"] = report["input_rows"] - report["output_rows"]
    failures: list[str] = []

    if report["output_rows"] > report["input_rows"]:
        failures.append("Step 4 grew row count")

    if not df_step4.empty:
        months = pd.to_datetime(df_step4["date"]).dt.month.unique().tolist()
        bad_months = sorted(set(int(m) for m in months) - set(cfg.fire_season_months))
        if bad_months:
            failures.append(
                f"Months outside fire_season_months {list(cfg.fire_season_months)}: "
                f"{bad_months}"
            )
        report["stats"]["month_counts"] = {
            int(m): int(c)
            for m, c in pd.to_datetime(df_step4["date"])
            .dt.month.value_counts()
            .sort_index()
            .items()
        }

    if golden_path is not None and golden_path.exists():
        step4_path = cfg.step_output(4)
        if step4_path.exists() and golden_path.exists():
            if step4_path.read_bytes() != golden_path.read_bytes():
                failures.append(
                    f"golden_positives.parquet does not match step 4 output "
                    f"({golden_path} vs {step4_path})"
                )

    report["failures"] = failures
    report["passed"] = not failures
    return report


def write_audit(report: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("wrote %s (passed=%s)", path, report["passed"])
    return path


def assert_step_passed(cfg: Phase1Config, step: int) -> None:
    """Refuse to start step k+1 unless step k's audit JSON is on disk and green."""
    if step < 0:
        return
    name = STEP_NAMES[step]
    audit_path = cfg.step_audit_path(step, name)
    if not audit_path.exists():
        raise RuntimeError(
            f"Cannot continue: missing audit for step {step} at {audit_path}. "
            f"Run the prior step first."
        )
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    if not payload.get("passed", False):
        failures = payload.get("failures", [])
        raise AssertionError(
            f"Step {step} audit at {audit_path} did not pass; failures={failures}"
        )


def run_step_audit(
    cfg: Phase1Config,
    step: int,
    *,
    df_post: pd.DataFrame,
    df_pre: pd.DataFrame | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch to the per-step auditor, write the JSON, and raise on failure."""
    name = STEP_NAMES[step]
    if step == 0:
        report = audit_step0(
            cfg,
            df_post,
            raw_text_prefilter_count=(extra or {}).get("raw_text_prefilter_count"),
        )
    elif step == 1:
        if df_pre is None:
            raise ValueError("step 1 audit requires df_pre")
        report = audit_step1(cfg, df_post, df_pre)
    elif step == 2:
        if df_pre is None:
            raise ValueError("step 2 audit requires df_pre")
        report = audit_step2(cfg, df_post, df_pre)
    elif step == 3:
        if df_pre is None:
            raise ValueError("step 3 audit requires df_pre")
        report = audit_step3(cfg, df_post, df_pre)
    elif step == 4:
        if df_pre is None:
            raise ValueError("step 4 audit requires df_pre")
        report = audit_step4(
            cfg,
            df_post,
            df_pre,
            golden_path=(extra or {}).get("golden_path"),
        )
    else:
        raise KeyError(f"No auditor for step {step}")

    write_audit(report, cfg.step_audit_path(step, name))
    if not report["passed"]:
        raise AssertionError(f"Step {step} audit failed: {report['failures']}")
    return report


def reaudit_all(cfg: Phase1Config) -> dict[int, dict[str, Any]]:
    """Re-run every per-step audit against existing parquets without rebuilding."""
    reports: dict[int, dict[str, Any]] = {}
    raw_text_count: int | None = None
    if cfg.fires_audit_output.exists():
        try:
            payload = json.loads(cfg.fires_audit_output.read_text(encoding="utf-8"))
            raw_text_count = int(payload["raw_scan"]["prefiltered_rows_total"])
        except (KeyError, ValueError, OSError):
            raw_text_count = None

    df_prev: pd.DataFrame | None = None
    for step in range(5):
        out_path = cfg.step_output(step)
        if not out_path.exists():
            raise FileNotFoundError(
                f"Missing parquet for step {step}: {out_path}. Run "
                f"`make refine-positives-step{step}` first."
            )
        df_cur = pd.read_parquet(out_path)
        if "date" in df_cur.columns:
            df_cur["date"] = pd.to_datetime(df_cur["date"]).dt.normalize()

        if step == 0:
            extra = {"raw_text_prefilter_count": raw_text_count}
            reports[step] = run_step_audit(cfg, step, df_post=df_cur, extra=extra)
        elif step == 4:
            reports[step] = run_step_audit(
                cfg,
                step,
                df_post=df_cur,
                df_pre=df_prev,
                extra={"golden_path": cfg.golden_positives_path},
            )
        else:
            reports[step] = run_step_audit(cfg, step, df_post=df_cur, df_pre=df_prev)
        df_prev = df_cur
    logger.info("re-audited %d steps", len(reports))
    return reports


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Re-run every Phase 1a per-step audit against existing parquets."
    )
    parser.add_argument("--config", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        reaudit_all(Phase1Config.from_yaml(args.config))
    except Exception as exc:
        logger.exception("audit_positive_steps failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
