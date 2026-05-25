# src/preprocessing/ewma.py
"""Causal Exponentially Weighted Moving Average lags for Stage 4."""

from __future__ import annotations

from typing import Iterable

import pandas as pd


def add_ewma_features(
    df: pd.DataFrame,
    columns: Iterable[str],
    half_lives_days: Iterable[int],
    naming: str = "{var}_ewma_{halflife}d",
    *,
    group_col: str = "sample_id",
    lag_col: str = "lag_days",
    min_history_days: int = 1,
) -> pd.DataFrame:
    """Collapse per-sample history rows into causal EWMA lag features.

    The input must contain one or more historical rows per `group_col`, where
    `lag_col` is the positive number of days before the target date. Rows are
    sorted from oldest to newest before EWMA is applied, then the most recent
    historical row is kept. This means the output contains exactly one row per
    sample id and no target-day value is used unless the caller explicitly
    included `lag_days == 0` in the history table.
    """
    columns = tuple(columns)
    half_lives = tuple(int(v) for v in half_lives_days)
    if not columns:
        raise ValueError("At least one EWMA source column is required.")
    if not half_lives:
        raise ValueError("At least one EWMA half-life is required.")
    required = [group_col, lag_col, *columns]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"EWMA history table missing columns: {missing}")
    if int(min_history_days) < 1:
        raise ValueError("min_history_days must be >= 1.")

    work = df[required].copy()
    work[lag_col] = pd.to_numeric(work[lag_col], errors="coerce")
    if work[lag_col].isna().any():
        raise ValueError("EWMA history contains non-numeric lag values.")
    for col in columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.sort_values([group_col, lag_col], ascending=[True, False])
    for col in columns:
        for half_life in half_lives:
            out_col = naming.format(var=col, halflife=int(half_life))
            work[out_col] = work.groupby(group_col, sort=False)[col].transform(
                lambda values: values.ewm(
                    halflife=int(half_life),
                    adjust=False,
                    ignore_na=True,
                    min_periods=int(min_history_days),
                ).mean()
            )

    out_cols = [
        naming.format(var=col, halflife=int(half_life))
        for col in columns
        for half_life in half_lives
    ]
    latest = (
        work.sort_values([group_col, lag_col], ascending=[True, True])
        .drop_duplicates(subset=[group_col], keep="first")
        .reset_index(drop=True)
    )
    return latest[[group_col, *out_cols]]
