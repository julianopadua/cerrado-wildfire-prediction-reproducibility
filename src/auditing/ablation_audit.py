# src/auditing/ablation_audit.py
"""Cross-stage ablation invariants audit.

Checks performed across data/processed/stage{1..4}.parquet:
- Identical row count.
- Identical (date, spatial_unit_id) key set.
- Strict column nesting: cols(stage k-1) is a subset of cols(stage k).
- No new rows or removed rows between stages (granularity preservation).

Outputs reports/audits/ablation_audit.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.preprocessing.ablation_builder import stage_feature_cols
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "Makefile").exists() and (parent / "config" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


def _stage_path(root: Path, stage: int, *, target: str) -> Path:
    suffix = "" if target == "train" else "_aoi_test"
    return root / "data" / "processed" / f"stage{stage}{suffix}.parquet"


def _identity(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["sample_id", "date", "lat", "lon", "label"]
    if "aoi_id" in df.columns:
        cols.append("aoi_id")
    out = df[cols].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out.sort_values(cols).reset_index(drop=True)


def _compare_pair(
    root: Path, previous_stage: int, current_stage: int, *, target: str
) -> dict:
    previous_path = _stage_path(root, previous_stage, target=target)
    current_path = _stage_path(root, current_stage, target=target)
    failures: list[str] = []
    previous = pd.read_parquet(previous_path)
    current = pd.read_parquet(current_path)
    if len(previous) != len(current):
        failures.append(
            f"Row count drift: stage{previous_stage}={len(previous)} "
            f"stage{current_stage}={len(current)}"
        )
    if not _identity(previous).equals(_identity(current)):
        failures.append("Sample identity or labels changed.")
    previous_features = set(stage_feature_cols(previous_stage))
    current_features = set(stage_feature_cols(current_stage))
    if not previous_features < current_features:
        failures.append("Feature columns are not strictly nested.")
    return {
        "target": target,
        "previous_stage": previous_stage,
        "current_stage": current_stage,
        "passed": not failures,
        "failures": failures,
        "previous_path": str(previous_path),
        "current_path": str(current_path),
    }


def audit_ablation(report_dir: Path) -> int:
    root = _project_root()
    report_dir = report_dir if report_dir.is_absolute() else root / report_dir
    report_dir.mkdir(parents=True, exist_ok=True)

    existing_stages = [
        stage
        for stage in (1, 2, 3, 4)
        if _stage_path(root, stage, target="train").exists()
        and _stage_path(root, stage, target="aoi_test").exists()
    ]
    failures: list[str] = []
    comparisons: list[dict] = []
    for previous_stage, current_stage in zip(existing_stages, existing_stages[1:]):
        if current_stage != previous_stage + 1:
            failures.append(
                f"Non-consecutive stage gap: stage{previous_stage} -> stage{current_stage}"
            )
            continue
        for target in ("train", "aoi_test"):
            block = _compare_pair(root, previous_stage, current_stage, target=target)
            comparisons.append(block)
            failures.extend(
                f"{target} stage{previous_stage}->stage{current_stage}: {msg}"
                for msg in block["failures"]
            )

    report = {
        "passed": not failures,
        "failures": failures,
        "existing_stages": existing_stages,
        "comparisons": comparisons,
    }
    out_path = report_dir / "ablation_audit.json"
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("wrote %s", out_path)
    return 0 if report["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-stage ablation audit")
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    return audit_ablation(args.report_dir)


if __name__ == "__main__":
    raise SystemExit(main())
