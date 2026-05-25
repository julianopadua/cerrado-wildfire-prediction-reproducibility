# src/models/base.py
"""Common interface for the LR / RF / XGBoost benchmark triad."""

from __future__ import annotations

from typing import Any, Protocol


class Classifier(Protocol):
    name: str

    def fit(self, X: Any, y: Any, **kwargs: Any) -> "Classifier": ...
    def predict_proba(self, X: Any) -> Any: ...
    def feature_importance(self) -> Any: ...


class TunableModel(Protocol):
    name: str

    @staticmethod
    def search_space(trial: Any) -> dict[str, Any]: ...

    @staticmethod
    def build(params: dict[str, Any], *, seed: int) -> Any: ...
