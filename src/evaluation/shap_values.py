# src/evaluation/shap_values.py
"""SHAP value computation helpers shared by training and evaluation."""

from __future__ import annotations

import numpy as np

from src.models import logistic, random_forest, xgboost_model
from src.utils.logging import get_logger

logger = get_logger(__name__)


def normalize_binary_shap(values, *, n_features: int) -> np.ndarray | None:
    """Coerce common SHAP binary-class return shapes to rows x features."""
    arr = np.asarray(values)
    if arr.ndim == 3:
        if arr.shape[1] == n_features and arr.shape[2] >= 2:
            arr = arr[:, :, 1]
        elif arr.shape[0] >= 2 and arr.shape[2] == n_features:
            arr = arr[1, :, :]
        elif arr.shape[1] == n_features and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            logger.warning("Unsupported SHAP shape: %s", arr.shape)
            return None
    if arr.ndim == 1 and arr.shape[0] == n_features:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != n_features:
        logger.warning("Unsupported SHAP shape: %s", arr.shape)
        return None
    return arr


def compute_shap_values(
    model_name: str, model, x_sample: np.ndarray
) -> np.ndarray | None:
    """Return SHAP values for the positive class. Returns None on failure."""
    try:
        import shap
    except ImportError:
        logger.warning("shap is not installed; skipping SHAP computation.")
        return None
    try:
        if model_name in (random_forest.NAME, xgboost_model.NAME):
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(x_sample)
            if isinstance(values, list):
                values = values[1] if len(values) == 2 else values[-1]
            return normalize_binary_shap(values, n_features=x_sample.shape[1])
        if model_name == logistic.NAME:
            scaler = model.named_steps["scaler"]
            clf = model.named_steps["clf"]
            x_scaled = scaler.transform(x_sample)
            explainer = shap.LinearExplainer(
                clf, x_scaled, feature_perturbation="interventional"
            )
            values = explainer.shap_values(x_scaled)
            return normalize_binary_shap(values, n_features=x_sample.shape[1])
    except Exception as exc:  # SHAP version skew is the main culprit
        logger.warning("SHAP failed for %s: %s", model_name, exc)
    return None
