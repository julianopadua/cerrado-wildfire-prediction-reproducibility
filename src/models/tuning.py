# src/models/tuning.py
"""Optuna-driven hyperparameter optimization with TimeSeriesSplit folds.

The objective maximizes mean PR-AUC across `n_splits` TimeSeriesSplit folds,
identical to the splits used downstream for evaluation. Optuna runs sequential
(`n_jobs=1`) so model-internal threading does not oversubscribe CPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd

from src.evaluation.metrics import all_classification_metrics
from src.models import logistic, random_forest, xgboost_model
from src.preprocessing.splits import time_series_folds
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Quiet Optuna's per-trial INFO chatter; we log a single summary line.
optuna.logging.set_verbosity(optuna.logging.WARNING)


REGISTRY = {
    logistic.NAME: logistic,
    random_forest.NAME: random_forest,
    xgboost_model.NAME: xgboost_model,
}


@dataclass
class TuningOutcome:
    best_params: dict[str, Any]
    best_value: float
    n_trials: int
    history: list[dict[str, Any]]


def _model_factory(name: str, params: dict[str, Any], seed: int) -> Any:
    module = REGISTRY[name]
    return module.build(params, seed=seed)


def _maybe_inject_scale_pos_weight(
    name: str, params: dict[str, Any], y_train: np.ndarray
) -> dict[str, Any]:
    if name == xgboost_model.NAME:
        params = dict(params)
        params.setdefault(
            "scale_pos_weight", xgboost_model.scale_pos_weight_from(y_train)
        )
    return params


def tune(
    model_name: str,
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    label_col: str = "label",
    date_col: str = "date",
    n_splits: int = 5,
    n_trials: int = 30,
    timeout_seconds: int | None = 600,
    seed: int = 42,
) -> TuningOutcome:
    if model_name not in REGISTRY:
        raise KeyError(f"Unknown model: {model_name}. Available: {list(REGISTRY)}")
    module = REGISTRY[model_name]

    history: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = module.search_space(trial)
        scores: list[float] = []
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

            fold_params = _maybe_inject_scale_pos_weight(model_name, params, y_train)
            estimator = _model_factory(model_name, fold_params, seed)
            estimator.fit(x_train, y_train)
            y_score = estimator.predict_proba(x_val)[:, 1]
            metrics = all_classification_metrics(y_val, y_score)
            score = metrics["pr_auc"]
            if not np.isfinite(score):
                score = 0.0
            scores.append(score)
            trial.report(float(np.mean(scores)), step=k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=2)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    def _record(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        history.append(
            {
                "trial": trial.number,
                "value": (None if trial.value is None else float(trial.value)),
                "params": trial.params,
                "state": trial.state.name,
            }
        )

    started = time.perf_counter()
    study.optimize(
        objective,
        n_trials=int(n_trials),
        timeout=timeout_seconds,
        n_jobs=1,
        callbacks=[_record],
        gc_after_trial=True,
    )
    elapsed = time.perf_counter() - started
    best_value = (
        float(study.best_value) if study.best_trial is not None else float("nan")
    )
    logger.info(
        "tuning complete: model=%s n_trials=%d best=%.4f elapsed=%.1fs",
        model_name,
        len(study.trials),
        best_value,
        elapsed,
    )
    return TuningOutcome(
        best_params=dict(study.best_params),
        best_value=best_value,
        n_trials=len(study.trials),
        history=history,
    )


def make_factory(
    model_name: str, best_params: dict[str, Any], *, seed: int
) -> Callable[[], Any]:
    """Return a zero-arg callable that builds a fresh estimator with these params."""
    if model_name not in REGISTRY:
        raise KeyError(f"Unknown model: {model_name}")

    def _factory() -> Any:
        params = dict(best_params)
        return _model_factory(model_name, params, seed)

    return _factory
