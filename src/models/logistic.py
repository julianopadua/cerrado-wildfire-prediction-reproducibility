# src/models/logistic.py
"""Logistic Regression (linear reference baseline) wrapper.

Uses a sklearn Pipeline (StandardScaler -> LogisticRegression) so the
estimator interface is uniform across the triad. Hyperparameters tuned via
`src.models.tuning`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = "logistic"


def build(params: dict[str, Any], *, seed: int) -> Pipeline:
    """Build a fresh `Pipeline(StandardScaler -> LogisticRegression)`."""
    estimator = LogisticRegression(
        C=float(params.get("C", 1.0)),
        class_weight=params.get("class_weight"),
        solver="lbfgs",
        max_iter=int(params.get("max_iter", 1000)),
        n_jobs=None,
        random_state=int(seed),
    )
    return Pipeline(steps=[("scaler", StandardScaler()), ("clf", estimator)])


def search_space(trial: Any) -> dict[str, Any]:
    return {
        "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


def feature_importance(model: Pipeline) -> np.ndarray:
    clf: LogisticRegression = model.named_steps["clf"]
    coef = np.asarray(clf.coef_).ravel()
    return np.abs(coef)
