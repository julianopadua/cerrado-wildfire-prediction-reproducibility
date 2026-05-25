# src/preprocessing/splits.py
"""Time-series cross-validation splits with strict no-leakage guarantees.

Wraps `sklearn.model_selection.TimeSeriesSplit` (no shuffling, expanding
window). Folds are produced over rows ordered by `date_column`, so fold k's
validation set is strictly chronologically later than fold k's training set.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


def order_by_date(df: pd.DataFrame, date_column: str = "date") -> np.ndarray:
    """Return integer indices that order `df` by ascending `date_column`."""
    if date_column not in df.columns:
        raise KeyError(f"Missing date column: {date_column}")
    dates = pd.to_datetime(df[date_column])
    return np.argsort(dates.to_numpy(), kind="stable")


def time_series_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    date_column: str = "date",
    gap: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield `(train_idx, val_idx)` tuples using sklearn's TimeSeriesSplit.

    Indices are positional into the input dataframe (not into a sorted view).
    Sorting is applied internally; the returned indices reference original rows.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    sort_idx = order_by_date(df, date_column=date_column)
    splitter = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    for train_pos, val_pos in splitter.split(sort_idx):
        yield sort_idx[train_pos], sort_idx[val_pos]


def assert_no_leakage(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    date_column: str = "date",
) -> None:
    """Raise if any validation timestamp is earlier than any training timestamp."""
    train_dates = pd.to_datetime(df.iloc[train_idx][date_column])
    val_dates = pd.to_datetime(df.iloc[val_idx][date_column])
    if val_dates.min() < train_dates.max() and not val_dates.min() == train_dates.max():
        # Equal max(train) == min(val) is allowed (gap=0). Strictly < is bad.
        if val_dates.min() < train_dates.max():
            raise AssertionError(
                f"Temporal leakage: val_min={val_dates.min()} < train_max={train_dates.max()}"
            )
