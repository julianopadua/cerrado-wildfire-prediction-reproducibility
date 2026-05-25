# src/models/random_forest.py
"""Random Forest (sklearn) bagging baseline wrapper.

We deliberately use `sklearn.ensemble.RandomForestClassifier` instead of
LightGBM-with-`boosting_type='rf'`. The ablation contrasts a bagged ensemble
of CART trees (sklearn RF) against a sequential boosting ensemble (XGBoost),
and that contrast is muddied if both implementations come from histogram-based
GBDT machinery.

Memory: with `n_estimators<=500, max_depth<=20` on ~91 k rows x 8 features
expected peak is ~3-4 GB. `n_jobs=-1` parallelises tree building across cores.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

NAME = "random_forest"


def build(params: dict[str, Any], *, seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=int(params.get("n_estimators", 300)),
        max_depth=params.get("max_depth"),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        max_features=params.get("max_features", "sqrt"),
        class_weight=params.get("class_weight"),
        bootstrap=True,
        n_jobs=-1,
        random_state=int(seed),
    )


def search_space(trial: Any) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 6, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2", 0.5]
        ),
        "class_weight": trial.suggest_categorical(
            "class_weight", [None, "balanced", "balanced_subsample"]
        ),
    }


def feature_importance(model: RandomForestClassifier) -> np.ndarray:
    return np.asarray(model.feature_importances_, dtype=float)
