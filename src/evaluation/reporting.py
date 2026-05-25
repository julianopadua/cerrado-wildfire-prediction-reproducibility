# src/evaluation/reporting.py
"""Aggregate per-run JSON evaluations into a comparison table.

Reads reports/evaluations/**/*.json and produces a CSV with one row per
(stage, model, aoi, run) record and the validation and AOI test metric summaries.
Stage-wise AOI test and CV validation metric trend figures are rendered separately
by `src.visualization.stage_metric_trends` and wired through the Makefile.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


METRIC_KEYS = ("pr_auc", "roc_auc", "f1", "precision", "recall", "accuracy", "brier")


def _flatten_record(payload: dict) -> dict[str, object]:
    record: dict[str, object] = {
        "stage": payload.get("stage"),
        "model": payload.get("model"),
        "aoi": payload.get("aoi"),
        "best_value": (payload.get("tuning") or {}).get("best_value"),
        "overfitting_flag": payload.get("overfitting_flag"),
        "train_time_seconds": (payload.get("timing") or {}).get("train_time_seconds"),
        "inference_time_seconds": (payload.get("timing") or {}).get(
            "inference_time_seconds"
        ),
    }
    aggregate = ((payload.get("cv") or {}).get("aggregate") or {}).get("val") or {}
    for metric in METRIC_KEYS:
        block = aggregate.get(metric) or {}
        record[f"cv_val_{metric}_mean"] = block.get("mean")
        record[f"cv_val_{metric}_std"] = block.get("std")

    aoi_test = payload.get("aoi_test") or {}
    for metric in METRIC_KEYS:
        record[f"aoi_test_{metric}"] = aoi_test.get(metric)
    record["aoi_test_n_pos"] = aoi_test.get("n_pos")
    record["aoi_test_n_neg"] = aoi_test.get("n_neg")
    record["aoi_test_low_n_warning"] = aoi_test.get("low_n_warning")
    return record


def aggregate_evaluations(eval_dir: Path, out_path: Path) -> int:
    if not eval_dir.exists():
        raise FileNotFoundError(f"Evaluation directory not found: {eval_dir}")
    records: list[dict[str, object]] = []
    for path in sorted(eval_dir.rglob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except json.JSONDecodeError as exc:
            logger.warning("Skipping %s: %s", path, exc)
            continue
        records.append(_flatten_record(payload))
    if not records:
        logger.warning("No evaluation JSON files found under %s", eval_dir)
        return 0
    df = pd.DataFrame(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("wrote %s (%d rows)", out_path, len(df))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return aggregate_evaluations(args.eval_dir, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
