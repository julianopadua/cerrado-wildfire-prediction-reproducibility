# src/evaluation/overfitting.py
"""Overfitting audit. Compares train and validation metrics per fold."""

from __future__ import annotations

from typing import Any


def overfitting_flag(
    train_metric: float,
    val_metric: float,
    threshold: float = 0.05,
) -> bool:
    raise NotImplementedError


def fold_gap_table(folds: Any) -> Any:
    raise NotImplementedError
