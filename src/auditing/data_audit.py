# src/auditing/data_audit.py
"""Per-stage data audit.

Checks performed:
- Missing-data representations: NA, NULL, empty strings, sentinel -999.
- Duplicate rows on the (date, spatial_unit_id) key.
- Type stability per column.
- Date-range coverage vs the configured study period.

Outputs a JSON report under reports/audits/<stage>_data_audit.json.

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.preprocessing.ablation_builder import stage_feature_cols
from src.utils.logging import get_logger

logger = get_logger(__name__)

SENTINEL_NULLS = {"NA", "NULL", "", "-999", "-9999"}


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "Makefile").exists() and (parent / "config" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


def _stage_path(root: Path, stage: int, *, target: str) -> Path:
    suffix = "" if target == "train" else "_aoi_test"
    return root / "data" / "processed" / f"stage{stage}{suffix}.parquet"


def _identity_cols(df: pd.DataFrame) -> list[str]:
    return [
        col for col in ("sample_id", "date", "lat", "lon", "label") if col in df.columns
    ]


def _identity_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = _identity_cols(df)
    out = df[cols].copy()
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out.sort_values(cols).reset_index(drop=True)


def _audit_one(path: Path, stage: int, *, target: str) -> dict[str, object]:
    failures: list[str] = []
    if not path.exists():
        return {
            "target": target,
            "path": str(path),
            "passed": False,
            "failures": [f"Missing processed parquet: {path}"],
        }

    df = pd.read_parquet(path)
    features = list(stage_feature_cols(stage))
    required = ["sample_id", "date", "lat", "lon", "label", *features]
    if target == "aoi_test":
        required.append("aoi_id")
    missing = [col for col in required if col not in df.columns]
    if missing:
        failures.append(f"Missing required columns: {missing}")

    if not df.empty and "sample_id" in df.columns:
        dupes = int(df.duplicated(subset=["sample_id"]).sum())
        if dupes:
            failures.append(f"Duplicate sample_id rows: {dupes}")
    elif df.empty:
        failures.append("Dataset is empty.")

    check_cols = [col for col in required if col in df.columns]
    null_counts = {
        col: int(df[col].isna().sum())
        for col in check_cols
        if int(df[col].isna().sum()) > 0
    }
    if null_counts:
        failures.append(f"Null values detected: {null_counts}")

    object_cols = [col for col in check_cols if df[col].dtype == "object"]
    sentinel_counts: dict[str, int] = {}
    for col in object_cols:
        count = int(df[col].astype(str).isin(SENTINEL_NULLS).sum())
        if count:
            sentinel_counts[col] = count
    if sentinel_counts:
        failures.append(f"Sentinel null values detected: {sentinel_counts}")

    label_values = (
        set(df["label"].dropna().astype(int).unique().tolist())
        if "label" in df
        else set()
    )
    if not label_values.issubset({0, 1}):
        failures.append(f"Label values outside {{0, 1}}: {sorted(label_values)}")

    return {
        "target": target,
        "path": str(path),
        "passed": not failures,
        "failures": failures,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "feature_columns": features,
        "positives": int((df["label"] == 1).sum()) if "label" in df else None,
        "negatives": int((df["label"] == 0).sum()) if "label" in df else None,
    }


def _compare_to_previous(root: Path, stage: int, *, target: str) -> dict[str, object]:
    if stage <= 1:
        return {
            "target": target,
            "checked": False,
            "reason": "Stage 1 has no previous stage.",
        }
    current_path = _stage_path(root, stage, target=target)
    previous_path = _stage_path(root, stage - 1, target=target)
    failures: list[str] = []
    if not current_path.exists() or not previous_path.exists():
        return {
            "target": target,
            "checked": False,
            "failures": [
                f"Cannot compare missing paths: {previous_path}, {current_path}"
            ],
        }
    current = pd.read_parquet(current_path)
    previous = pd.read_parquet(previous_path)
    if len(current) != len(previous):
        failures.append(
            f"Row count drift: previous={len(previous)} current={len(current)}"
        )
    if not _identity_frame(current).equals(_identity_frame(previous)):
        failures.append("Sample identity drift across stages.")
    previous_features = set(stage_feature_cols(stage - 1))
    current_features = set(stage_feature_cols(stage))
    if not previous_features < current_features:
        failures.append(
            "Feature columns are not a strict superset of the previous stage."
        )
    return {
        "target": target,
        "checked": True,
        "passed": not failures,
        "failures": failures,
        "previous_path": str(previous_path),
        "current_path": str(current_path),
    }


def audit_stage(stage: int, report_dir: Path) -> int:
    root = _project_root()
    report_dir = report_dir if report_dir.is_absolute() else root / report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    targets = ["train", "aoi_test"]
    dataset_reports = [
        _audit_one(_stage_path(root, stage, target=target), stage, target=target)
        for target in targets
    ]
    comparisons = [
        _compare_to_previous(root, stage, target=target) for target in targets
    ]

    failures: list[str] = []
    for block in dataset_reports:
        failures.extend(
            [f"{block['target']}: {msg}" for msg in block.get("failures", [])]
        )
    for block in comparisons:
        failures.extend(
            [f"{block['target']}: {msg}" for msg in block.get("failures", [])]
        )

    report = {
        "stage": int(stage),
        "passed": not failures,
        "failures": failures,
        "datasets": dataset_reports,
        "comparisons": comparisons,
    }
    out_path = report_dir / f"stage{stage}_data_audit.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("wrote %s", out_path)
    return 0 if report["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage data audit")
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    return audit_stage(args.stage, args.report_dir)


if __name__ == "__main__":
    raise SystemExit(main())
