# src/models/xgboost_model.py
"""XGBoost (gradient boosting) baseline wrapper.

`tree_method='hist'` is the lightest memory-wise path; `scale_pos_weight` is
fixed per-fold from the empirical class ratio so the imbalance correction is
data-derived rather than searched.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from xgboost import XGBClassifier

NAME = "xgboost"


def build(params: dict[str, Any], *, seed: int) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=int(params.get("n_estimators", 400)),
        max_depth=int(params.get("max_depth", 6)),
        learning_rate=float(params.get("learning_rate", 0.05)),
        subsample=float(params.get("subsample", 0.9)),
        colsample_bytree=float(params.get("colsample_bytree", 0.8)),
        min_child_weight=int(params.get("min_child_weight", 1)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        scale_pos_weight=float(params.get("scale_pos_weight", 1.0)),
        tree_method="hist",
        eval_metric="aucpr",
        n_jobs=-1,
        random_state=int(seed),
        verbosity=0,
    )


def search_space(trial: Any) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def feature_importance(model: XGBClassifier) -> np.ndarray:
    return np.asarray(model.feature_importances_, dtype=float)


def scale_pos_weight_from(y: np.ndarray) -> float:
    """Empirical class-imbalance correction. n_neg / n_pos."""
    y = np.asarray(y).astype(int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0:
        return 1.0
    return float(n_neg / max(1, n_pos))
