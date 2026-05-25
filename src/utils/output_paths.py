# src/utils/output_paths.py
"""Canonical paths for model outputs, reports, and figures."""

from __future__ import annotations

from pathlib import Path

STAGE_SLUGS = {
    1: "stage1_atmospheric",
    2: "stage2_surface",
    3: "stage3_topography",
    4: "stage4_temporal",
}

CV_VAL_SPLIT = "cv_val"


def stage_slug(stage: int) -> str:
    """Return the stable directory slug for an ablation stage."""
    try:
        return STAGE_SLUGS[int(stage)]
    except KeyError as exc:
        raise ValueError(f"Unknown stage: {stage}") from exc


def aoi_report_dir(base_dir: Path, stage: int, model_name: str, aoi: str) -> Path:
    """Directory for all per-AOI report files for one stage-model pair."""
    return base_dir / stage_slug(stage) / model_name / aoi


def model_artifact_dir(base_dir: Path, stage: int, model_name: str) -> Path:
    """Directory for model-side artifacts that are not figures."""
    return base_dir / stage_slug(stage) / model_name


def feature_importance_path(base_dir: Path, stage: int, model_name: str) -> Path:
    return (
        model_artifact_dir(base_dir, stage, model_name) / "feature_importance.parquet"
    )


def shap_values_path(base_dir: Path, stage: int, model_name: str, aoi: str) -> Path:
    return model_artifact_dir(base_dir, stage, model_name) / aoi / "shap_values.parquet"


def interpret_split_dir(
    base_dir: Path, stage: int, model_name: str, split: str = CV_VAL_SPLIT
) -> Path:
    """Directory for pooled training-region interpretability artifacts (not per AOI)."""
    return model_artifact_dir(base_dir, stage, model_name) / split


def interpret_shap_values_path(
    base_dir: Path, stage: int, model_name: str, split: str = CV_VAL_SPLIT
) -> Path:
    return interpret_split_dir(base_dir, stage, model_name, split) / "shap_values.parquet"


def interpret_predictions_path(
    base_dir: Path, stage: int, model_name: str, split: str = CV_VAL_SPLIT
) -> Path:
    return interpret_split_dir(base_dir, stage, model_name, split) / "predictions.parquet"


def interpret_figure_dir(
    fig_dir: Path, stage: int, model_name: str, split: str = CV_VAL_SPLIT
) -> Path:
    """Figure directory for pooled CV-validation interpretability (under reports/figures)."""
    return fig_dir / stage_slug(stage) / model_name / split


def interpret_figure_path(
    fig_dir: Path,
    stage: int,
    model_name: str,
    kind: str,
    *,
    split: str = CV_VAL_SPLIT,
) -> Path:
    return interpret_figure_dir(fig_dir, stage, model_name, split) / f"{kind}.png"


def interpret_stage_figure_dir(
    fig_dir: Path, stage: int, split: str = CV_VAL_SPLIT
) -> Path:
    """Stage-level CV-validation figures (all models on one chart)."""
    return fig_dir / stage_slug(stage) / split


def interpret_stage_figure_path(
    fig_dir: Path, stage: int, kind: str, *, split: str = CV_VAL_SPLIT
) -> Path:
    return interpret_stage_figure_dir(fig_dir, stage, split) / f"{kind}.png"


def train_eval_path(
    base_dir: Path, stage: int, model_name: str, aoi: str, timestamp: str
) -> Path:
    return aoi_report_dir(base_dir, stage, model_name, aoi) / f"train_{timestamp}.json"


def eval_path(
    base_dir: Path, stage: int, model_name: str, aoi: str, timestamp: str
) -> Path:
    return aoi_report_dir(base_dir, stage, model_name, aoi) / f"eval_{timestamp}.json"


def figure_path(
    base_dir: Path, stage: int, model_name: str, aoi: str, kind: str
) -> Path:
    return aoi_report_dir(base_dir, stage, model_name, aoi) / f"{kind}.png"
