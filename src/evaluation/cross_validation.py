# src/evaluation/cross_validation.py
"""Time-series cross-validation runner.

Runs a model factory across `n_splits` TimeSeriesSplit folds, computes the
metric bundle on train and validation, and aggregates with mean / std / 95%
normal-approximation confidence interval. Returns the per-fold rows + the
aggregated dict.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.evaluation.metrics import all_classification_metrics
from src.preprocessing.splits import time_series_folds
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class FoldResult:
    fold: int
    train_metrics: dict[str, Any]
    val_metrics: dict[str, Any]
    train_time_seconds: float
    inference_time_seconds: float


ModelFactory = Callable[[], Any]


def aggregate(metrics_per_fold: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate scalar metrics across folds (ignores `confusion`)."""
    keys = [k for k in metrics_per_fold[0].keys() if k != "confusion"]
    out: dict[str, dict[str, Any]] = {}
    for key in keys:
        values = np.array(
            [m[key] for m in metrics_per_fold if isinstance(m[key], (int, float))],
            dtype=float,
        )
        if len(values) == 0 or np.all(np.isnan(values)):
            out[key] = {"mean": None, "std": None, "ci95": [None, None]}
            continue
        finite = values[np.isfinite(values)]
        if len(finite) == 0:
            out[key] = {"mean": None, "std": None, "ci95": [None, None]}
            continue
        mean = float(finite.mean())
        std = float(finite.std(ddof=1)) if len(finite) > 1 else 0.0
        half = 1.96 * std / np.sqrt(len(finite)) if len(finite) > 0 else 0.0
        out[key] = {
            "mean": mean,
            "std": std,
            "ci95": [float(mean - half), float(mean + half)],
            "n_folds": int(len(finite)),
        }
    return out


def cv_run(
    model_factory: ModelFactory,
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    label_col: str = "label",
    date_col: str = "date",
    n_splits: int = 5,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Run a model factory across TimeSeriesSplit folds.

    Returns a dict with per-fold results, aggregate metrics, and timing.
    The model factory is called once per fold so each fold trains a clean model.
    """
    if df.empty:
        raise ValueError("Empty dataframe passed to cv_run")
    folds: list[FoldResult] = []
    for k, (train_idx, val_idx) in enumerate(
        time_series_folds(df, n_splits=n_splits, date_column=date_col),
        start=1,
    ):
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        x_train = train_df[feature_cols].to_numpy()
        x_val = val_df[feature_cols].to_numpy()
        y_train = train_df[label_col].astype(int).to_numpy()
        y_val = val_df[label_col].astype(int).to_numpy()

        model = model_factory()
        start = time.perf_counter()
        model.fit(x_train, y_train)
        train_time = time.perf_counter() - start

        start = time.perf_counter()
        y_train_score = model.predict_proba(x_train)[:, 1]
        y_val_score = model.predict_proba(x_val)[:, 1]
        inference_time = time.perf_counter() - start

        fold_result = FoldResult(
            fold=k,
            train_metrics=all_classification_metrics(y_train, y_train_score, threshold),
            val_metrics=all_classification_metrics(y_val, y_val_score, threshold),
            train_time_seconds=float(train_time),
            inference_time_seconds=float(inference_time),
        )
        folds.append(fold_result)
        logger.info(
            "fold=%d train_pr_auc=%.4f val_pr_auc=%.4f train_time=%.2fs",
            k,
            fold_result.train_metrics["pr_auc"],
            fold_result.val_metrics["pr_auc"],
            fold_result.train_time_seconds,
        )

    val_metrics = [f.val_metrics for f in folds]
    train_metrics = [f.train_metrics for f in folds]
    return {
        "folds": [
            {
                "fold": f.fold,
                "train": f.train_metrics,
                "val": f.val_metrics,
                "train_time_seconds": f.train_time_seconds,
                "inference_time_seconds": f.inference_time_seconds,
            }
            for f in folds
        ],
        "aggregate": {
            "val": aggregate(val_metrics),
            "train": aggregate(train_metrics),
        },
        "timing": {
            "train_time_seconds_mean": float(
                np.mean([f.train_time_seconds for f in folds])
            ),
            "inference_time_seconds_mean": float(
                np.mean([f.inference_time_seconds for f in folds])
            ),
        },
    }


def collect_cv_val_predictions(
    model_factory: ModelFactory,
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    label_col: str = "label",
    date_col: str = "date",
    n_splits: int = 5,
) -> pd.DataFrame:
    """Pool out-of-fold validation rows from TimeSeriesSplit (one score per row)."""
    if df.empty:
        raise ValueError("Empty dataframe passed to collect_cv_val_predictions")
    blocks: list[pd.DataFrame] = []
    for fold, (train_idx, val_idx) in enumerate(
        time_series_folds(df, n_splits=n_splits, date_column=date_col),
        start=1,
    ):
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx].copy()
        x_train = train_df[feature_cols].to_numpy()
        x_val = val_df[feature_cols].to_numpy()
        y_train = train_df[label_col].astype(int).to_numpy()
        model = model_factory()
        model.fit(x_train, y_train)
        val_df["y_score"] = model.predict_proba(x_val)[:, 1].astype(float)
        val_df["cv_fold"] = int(fold)
        blocks.append(val_df)
        logger.info(
            "cv_val fold=%d n_val=%d val_pr_auc=%.4f",
            fold,
            len(val_df),
            all_classification_metrics(
                val_df[label_col].astype(int).to_numpy(),
                val_df["y_score"].to_numpy(),
            )["pr_auc"],
        )
    return pd.concat(blocks, ignore_index=True)


def overfitting_flag(
    aggregate_block: dict[str, Any], *, metric: str = "pr_auc", threshold: float = 0.05
) -> bool:
    train = aggregate_block["train"].get(metric, {}).get("mean")
    val = aggregate_block["val"].get(metric, {}).get("mean")
    if train is None or val is None:
        return False
    return bool(train - val > threshold)
