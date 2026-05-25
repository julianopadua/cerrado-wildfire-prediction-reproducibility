# src/evaluation/metrics.py
"""Classification metrics used across the project.

Primary: PR-AUC. Secondary: ROC-AUC, F1, Precision, Recall, Accuracy, Brier.
All functions are thin sklearn wrappers with consistent return types.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def pr_auc(y_true: Any, y_score: Any) -> float:
    return float(average_precision_score(y_true, y_score))


def roc_auc(y_true: Any, y_score: Any) -> float:
    return float(roc_auc_score(y_true, y_score))


def f1(y_true: Any, y_pred: Any) -> float:
    return float(f1_score(y_true, y_pred, zero_division=0))


def precision(y_true: Any, y_pred: Any) -> float:
    return float(precision_score(y_true, y_pred, zero_division=0))


def recall(y_true: Any, y_pred: Any) -> float:
    return float(recall_score(y_true, y_pred, zero_division=0))


def accuracy(y_true: Any, y_pred: Any) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if len(y_true) == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def brier(y_true: Any, y_score: Any) -> float:
    return float(brier_score_loss(y_true, y_score))


def confusion(y_true: Any, y_pred: Any) -> dict[str, int]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def all_classification_metrics(
    y_true: Any, y_score: Any, threshold: float = 0.5
) -> dict[str, float]:
    """Compute the full metric bundle expected by the evaluation JSON contract."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_score_arr = np.asarray(y_score, dtype=float)
    y_pred = (y_score_arr >= threshold).astype(int)
    has_both_classes = len(np.unique(y_true_arr)) > 1
    cm = confusion(y_true_arr, y_pred)
    metrics = {
        "pr_auc": (
            float(pr_auc(y_true_arr, y_score_arr)) if has_both_classes else float("nan")
        ),
        "roc_auc": (
            float(roc_auc(y_true_arr, y_score_arr))
            if has_both_classes
            else float("nan")
        ),
        "precision": precision(y_true_arr, y_pred),
        "recall": recall(y_true_arr, y_pred),
        "f1": f1(y_true_arr, y_pred),
        "accuracy": accuracy(y_true_arr, y_pred),
        "brier": brier(y_true_arr, y_score_arr),
        "n_pos": int((y_true_arr == 1).sum()),
        "n_neg": int((y_true_arr == 0).sum()),
        "threshold": float(threshold),
        "confusion": cm,
    }
    return metrics
