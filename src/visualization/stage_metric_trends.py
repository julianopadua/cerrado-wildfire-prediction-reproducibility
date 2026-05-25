# src/visualization/stage_metric_trends.py
"""Render stage-wise metric trend figures from evaluation JSON files.

Supports AOI test metrics (eval or train JSON with ``aoi_test``) and mean
TimeSeriesSplit validation metrics from full training reports (``train_*.json``
with ``cv.aggregate.val``).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.utils.logging import get_logger
from src.utils.output_paths import STAGE_SLUGS

logger = get_logger(__name__)

METRICS = ("pr_auc", "roc_auc", "precision", "recall")
METRIC_LABELS = {
    "pr_auc": "PR-AUC",
    "roc_auc": "ROC-AUC",
    "precision": "Precision",
    "recall": "Recall",
}
MODEL_LABELS = {
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
MODEL_COLORS = {
    "logistic": "#4c78a8",
    "random_forest": "#59a14f",
    "xgboost": "#e15759",
}
MODEL_MARKERS = {
    "logistic": "o",
    "random_forest": "s",
    "xgboost": "^",
}
RUN_TIMESTAMP_RE = re.compile(r"^(?:train|eval)_(?P<timestamp>\d{8}T\d{6}Z)\.json$")
STAGE_BY_SLUG = {slug: stage for stage, slug in STAGE_SLUGS.items()}


@dataclass(frozen=True)
class EvaluationRecord:
    """Latest AOI test metrics for one stage, model, and AOI tuple."""

    stage: int
    stage_slug: str
    model: str
    aoi: str
    run_timestamp: str
    path: Path
    metrics: dict[str, float]


@dataclass(frozen=True)
class CvValRecord:
    """Latest mean CV validation metrics for one stage and model (global train set)."""

    stage: int
    stage_slug: str
    model: str
    run_timestamp: str
    path: Path
    metrics: dict[str, float]


def _stage_number(stage_value: Any) -> int | None:
    if isinstance(stage_value, int):
        return stage_value
    if isinstance(stage_value, str):
        if stage_value in STAGE_BY_SLUG:
            return STAGE_BY_SLUG[stage_value]
        match = re.search(r"stage(?P<stage>\d+)", stage_value)
        if match:
            return int(match.group("stage"))
    return None


def _run_timestamp(path: Path) -> str:
    match = RUN_TIMESTAMP_RE.match(path.name)
    if match:
        return match.group("timestamp")
    return ""


def _metric_mean_from_aggregate(val_block: Any, metric: str) -> float:
    if not isinstance(val_block, dict):
        return float("nan")
    entry = val_block.get(metric)
    if isinstance(entry, dict):
        mean = entry.get("mean")
        if mean is not None:
            return float(mean)
    return float("nan")


def _read_record(path: Path) -> EvaluationRecord | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning("Skipping malformed evaluation JSON %s: %s", path, exc)
        return None

    stage = _stage_number(payload.get("stage"))
    model = payload.get("model")
    aoi = payload.get("aoi")
    aoi_test = payload.get("aoi_test") or {}
    if stage is None or not model or not aoi:
        logger.warning("Skipping evaluation JSON with missing identifiers: %s", path)
        return None

    metrics: dict[str, float] = {}
    for metric in METRICS:
        value = aoi_test.get(metric)
        metrics[metric] = float(value) if value is not None else float("nan")

    if all(v != v for v in metrics.values()):
        return None

    return EvaluationRecord(
        stage=stage,
        stage_slug=STAGE_SLUGS.get(stage, f"stage{stage}"),
        model=str(model),
        aoi=str(aoi),
        run_timestamp=_run_timestamp(path),
        path=path,
        metrics=metrics,
    )


def _read_cv_val_record(path: Path) -> CvValRecord | None:
    if not path.name.startswith("train_"):
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning("Skipping malformed training report %s: %s", path, exc)
        return None

    stage = _stage_number(payload.get("stage"))
    model = payload.get("model")
    cv = payload.get("cv") or {}
    aggregate = cv.get("aggregate") or {}
    val_block = aggregate.get("val")
    if stage is None or not model:
        logger.warning("Skipping training JSON with missing stage or model: %s", path)
        return None
    if not isinstance(val_block, dict):
        logger.warning("Skipping training JSON without cv.aggregate.val: %s", path)
        return None

    metrics: dict[str, float] = {}
    for metric in METRICS:
        metrics[metric] = _metric_mean_from_aggregate(val_block, metric)

    return CvValRecord(
        stage=stage,
        stage_slug=STAGE_SLUGS.get(stage, f"stage{stage}"),
        model=str(model),
        run_timestamp=_run_timestamp(path),
        path=path,
        metrics=metrics,
    )


def collect_latest_records(eval_dir: Path) -> list[EvaluationRecord]:
    """Load the latest evaluation record for every stage, model, and AOI."""
    if not eval_dir.exists():
        raise FileNotFoundError(f"Evaluation directory not found: {eval_dir}")

    latest: dict[tuple[int, str, str], EvaluationRecord] = {}
    for path in sorted(eval_dir.rglob("*.json")):
        record = _read_record(path)
        if record is None:
            continue
        key = (record.stage, record.model, record.aoi)
        current = latest.get(key)
        if current is None:
            latest[key] = record
            continue
        if (record.run_timestamp, path.stat().st_mtime) >= (
            current.run_timestamp,
            current.path.stat().st_mtime,
        ):
            latest[key] = record
    return sorted(latest.values(), key=lambda r: (r.aoi, r.stage, r.model))


def collect_latest_cv_val_records(eval_dir: Path) -> list[CvValRecord]:
    """Load latest mean CV validation metrics per (stage, model) from train reports."""
    if not eval_dir.exists():
        raise FileNotFoundError(f"Evaluation directory not found: {eval_dir}")

    latest: dict[tuple[int, str], CvValRecord] = {}
    for path in sorted(eval_dir.rglob("train_*.json")):
        record = _read_cv_val_record(path)
        if record is None:
            continue
        key = (record.stage, record.model)
        current = latest.get(key)
        if current is None:
            latest[key] = record
            continue
        if (record.run_timestamp, path.stat().st_mtime) >= (
            current.run_timestamp,
            current.path.stat().st_mtime,
        ):
            latest[key] = record
    return sorted(latest.values(), key=lambda r: (r.stage, r.model))


def records_to_frame(records: list[EvaluationRecord]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for record in records:
        row: dict[str, object] = {
            "stage": record.stage,
            "stage_slug": record.stage_slug,
            "model": record.model,
            "model_label": MODEL_LABELS.get(record.model, record.model),
            "aoi": record.aoi,
            "run_timestamp": record.run_timestamp,
            "path": str(record.path),
        }
        row.update(record.metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def cv_val_records_to_frame(records: list[CvValRecord]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for record in records:
        row: dict[str, object] = {
            "stage": record.stage,
            "stage_slug": record.stage_slug,
            "model": record.model,
            "model_label": MODEL_LABELS.get(record.model, record.model),
            "run_timestamp": record.run_timestamp,
            "path": str(record.path),
        }
        row.update(record.metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def _rc() -> dict[str, object]:
    return {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }


def _stage_label(stage: int) -> str:
    return f"Stage {stage}"


def _render_metric_trend_panels(trend_df: pd.DataFrame, *, out_path: Path) -> Path:
    """Plot PR-AUC, ROC-AUC, precision, and recall vs stage by model."""
    if trend_df.empty:
        logger.warning("Empty trend frame; skipping %s", out_path)
        return out_path

    stages = sorted(int(v) for v in trend_df["stage"].dropna().unique().tolist())
    if not stages:
        logger.warning("No stage values; skipping %s", out_path)
        return out_path

    models = sorted(trend_df["model"].dropna().unique().tolist())
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(_rc()):
        fig, axes = plt.subplots(1, len(METRICS), figsize=(15.5, 4.2), sharex=True)
        for ax, metric in zip(axes, METRICS, strict=True):
            for model in models:
                model_df = (
                    trend_df[trend_df["model"] == model]
                    .sort_values("stage")
                    .dropna(subset=[metric])
                )
                if model_df.empty:
                    continue
                ax.plot(
                    model_df["stage"],
                    model_df[metric],
                    marker=MODEL_MARKERS.get(model, "o"),
                    linewidth=2.0,
                    markersize=5.5,
                    color=MODEL_COLORS.get(model),
                    label=MODEL_LABELS.get(model, model),
                )
            ax.set_ylabel(METRIC_LABELS[metric])
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks(stages)
            ax.set_xticklabels([_stage_label(s) for s in stages], rotation=0)
        for ax in axes:
            ax.set_xlabel("Ablation stage")

        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                ncol=min(len(labels), 3),
                frameon=False,
                bbox_to_anchor=(0.5, 1.06),
            )
        fig.tight_layout()
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
        plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path


def render_aoi_metric_trend(df: pd.DataFrame, *, aoi: str, out_path: Path) -> Path:
    """Render one four-panel metric trend figure for an AOI."""
    aoi_df = df[df["aoi"] == aoi].copy()
    return _render_metric_trend_panels(aoi_df, out_path=out_path)


def render_cv_val_metric_trend(df: pd.DataFrame, *, out_path: Path) -> Path:
    """Render one four-panel trend figure from mean CV validation metrics."""
    return _render_metric_trend_panels(df, out_path=out_path)


def render_stage_metric_trends(eval_dir: Path, out_dir: Path) -> int:
    """Render AOI test and CV validation stage metric trend figures."""
    out_dir.mkdir(parents=True, exist_ok=True)

    records_aoi = collect_latest_records(eval_dir)
    if records_aoi:
        df_aoi = records_to_frame(records_aoi)
        summary_path = out_dir / "latest_aoi_test_metrics.csv"
        df_aoi.to_csv(summary_path, index=False)
        logger.info("wrote %s (%d rows)", summary_path, len(df_aoi))
        for aoi in sorted(df_aoi["aoi"].dropna().unique().tolist()):
            safe_aoi = str(aoi).replace("/", "_")
            render_aoi_metric_trend(
                df_aoi,
                aoi=str(aoi),
                out_path=out_dir / f"{safe_aoi}_aoi_test_metrics.png",
            )
    else:
        logger.warning("No AOI test evaluation rows found under %s", eval_dir)

    records_cv = collect_latest_cv_val_records(eval_dir)
    if records_cv:
        df_cv = cv_val_records_to_frame(records_cv)
        cv_csv = out_dir / "latest_cv_val_metrics.csv"
        df_cv.to_csv(cv_csv, index=False)
        logger.info("wrote %s (%d rows)", cv_csv, len(df_cv))
        render_cv_val_metric_trend(df_cv, out_path=out_dir / "cv_val_metrics.png")
    else:
        logger.warning("No CV validation rows from train_*.json under %s", eval_dir)

    if not records_aoi and not records_cv:
        logger.warning("No evaluation JSON files found under %s", eval_dir)
        return 0

    parts: list[str] = []
    if records_aoi:
        n_aoi = len({r.aoi for r in records_aoi})
        parts.append(
            f"AOI test trends: {n_aoi} AOI(s), PNGs named <aoi>_aoi_test_metrics.png"
        )
    if records_cv:
        parts.append(
            "CV validation trend: single cv_val_metrics.png (global training folds, "
            "not per AOI)"
        )
    logger.info("metric trends done: %s", "; ".join(parts))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Render PR-AUC, ROC-AUC, precision, and recall trends by ablation stage "
            "(AOI test and mean CV validation). Does not render curves, SHAP, "
            "or spatial maps; use src.pipelines.evaluate (make eval or make figures)."
        )
    )
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    return render_stage_metric_trends(args.eval_dir, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
