# src/pipelines/train.py
"""Tune + train + evaluate one model on one stage and write the eval JSON.

Steps:

1. Load `data/processed/stage{N}.parquet` (training base; UC+ZA already excluded
   by Phase 1b constraint 4).
2. Tune hyperparameters with Optuna over TimeSeriesSplit folds on training data.
3. Run cross-validation with the best hyperparameters to capture per-fold
   train and validation metrics.
4. Refit on the full training set, persist the model.
5. Load the dedicated AOI test parquet `data/processed/stage{N}_aoi_test.parquet`
   (positives + 1:N pseudo-absences sampled inside UC+ZA by
   `src/data/sample_aoi_absences`) and compute per-AOI metrics on it.
6. Emit one evaluation JSON per AOI under `reports/evaluations/` plus feature
   importance and SHAP artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.evaluation.cross_validation import cv_run, overfitting_flag
from src.evaluation.metrics import all_classification_metrics
from src.evaluation.shap_values import compute_shap_values
from src.models import xgboost_model
from src.models.tuning import REGISTRY, TuningOutcome, make_factory, tune
from src.preprocessing.ablation_builder import stage_feature_cols
from src.utils.logging import get_logger
from src.utils.output_paths import (
    feature_importance_path,
    shap_values_path,
    stage_slug,
    train_eval_path,
)

logger = get_logger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    stage: int
    model_name: str
    seed: int
    processed_path: Path
    aoi_test_path: Path
    eval_dir: Path
    model_dir: Path
    artifacts_dir: Path
    n_splits: int
    overfit_threshold: float
    primary_metric: str
    n_trials: int
    timeout_seconds: int
    shap_subsample: int
    config_path: Path


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "Makefile").exists() and (parent / "config" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _config_hash(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _resolve_config(stage: int, model_name: str, seed: int) -> TrainConfig:
    root = _project_root()
    payload = _load_yaml(root / "config" / "config.yaml")
    modeling = payload.get("modeling", {})
    tuning = modeling.get("tuning", {})
    shap_block = modeling.get("shap", {})
    stage_block = payload.get(f"stage{stage}") or {}
    if "processed_path" not in stage_block:
        raise NotImplementedError(f"Stage {stage} modeling pipeline is not wired here.")
    processed = root / stage_block["processed_path"]
    aoi_key = f"stage{stage}_processed_path"
    if aoi_key not in payload["aoi_test"]:
        raise NotImplementedError(f"Stage {stage} AOI test path is not configured.")
    aoi_test = root / payload["aoi_test"][aoi_key]
    eval_dir = root / payload["paths"]["reports"] / "evaluations"
    model_dir = root / "models" / "trained" / f"stage{stage}" / model_name
    artifacts_dir = root / "models" / "artifacts"
    n_trials = int(tuning.get("max_trials_per_model", {}).get(model_name, 30))
    return TrainConfig(
        stage=stage,
        model_name=model_name,
        seed=seed,
        processed_path=processed,
        aoi_test_path=aoi_test,
        eval_dir=eval_dir,
        model_dir=model_dir,
        artifacts_dir=artifacts_dir,
        n_splits=int(modeling.get("cv_folds", 5)),
        overfit_threshold=float(modeling.get("overfitting_threshold", 0.05)),
        primary_metric=str(modeling.get("primary_metric", "pr_auc")),
        n_trials=n_trials,
        timeout_seconds=int(tuning.get("trial_timeout_seconds", 600)),
        shap_subsample=int(shap_block.get("test_subsample", 5000)),
        config_path=root / "config" / "config.yaml",
    )


def _load_training_set(processed_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(processed_path)
    if df.empty:
        raise ValueError(f"Empty training set: {processed_path}")
    return df


def _load_aoi_test(aoi_test_path: Path) -> pd.DataFrame:
    if not aoi_test_path.exists():
        raise FileNotFoundError(
            f"Missing AOI test parquet: {aoi_test_path}. "
            "Run `make sample-aoi-test`, `make extract-test STAGE=<stage>`, "
            "and `make preprocess-test STAGE=<stage>` before training."
        )
    df = pd.read_parquet(aoi_test_path)
    required = {"label", "aoi_id"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"AOI test parquet missing columns: {missing}")
    return df


def _bake_scale_pos_weight(model_name: str, params: dict, y_train: np.ndarray) -> dict:
    if model_name == xgboost_model.NAME:
        out = dict(params)
        out["scale_pos_weight"] = xgboost_model.scale_pos_weight_from(y_train)
        return out
    return params


def _persist_model(model, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def _persist_feature_importance(
    model_name: str, model, feature_cols: list[str], path: Path
) -> Path:
    module = REGISTRY[model_name]
    importance = module.feature_importance(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"feature": feature_cols, "importance": importance}).to_parquet(
        path, index=False
    )
    return path


def _aoi_metrics(
    model, aoi_df: pd.DataFrame, feature_cols: list[str]
) -> dict[str, object]:
    """Score an AOI test slice and emit the metrics block plus class counts."""
    if aoi_df.empty:
        return {"n_pos": 0, "n_neg": 0, "low_n_warning": True}
    y_score = model.predict_proba(aoi_df[feature_cols].to_numpy())[:, 1]
    y_true = aoi_df["label"].astype(int).to_numpy()
    block: dict[str, object] = dict(all_classification_metrics(y_true, y_score))
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    block["n_pos"] = n_pos
    block["n_neg"] = n_neg
    block["low_n_warning"] = n_pos < 10 or n_neg < 10
    return block


def run_training(cfg: TrainConfig) -> None:
    if not cfg.processed_path.exists():
        raise FileNotFoundError(
            f"Missing {cfg.processed_path}. Run preprocess STAGE={cfg.stage}."
        )
    train_df = _load_training_set(cfg.processed_path)
    aoi_test_df = _load_aoi_test(cfg.aoi_test_path)
    feature_cols = list(stage_feature_cols(cfg.stage))
    logger.info(
        "loaded stage%d: train=%d aoi_test=%d positives_train=%d",
        cfg.stage,
        len(train_df),
        len(aoi_test_df),
        int((train_df["label"] == 1).sum()),
    )

    outcome: TuningOutcome = tune(
        cfg.model_name,
        train_df,
        feature_cols,
        n_splits=cfg.n_splits,
        n_trials=cfg.n_trials,
        timeout_seconds=cfg.timeout_seconds,
        seed=cfg.seed,
    )

    y_train = train_df["label"].astype(int).to_numpy()
    final_params = _bake_scale_pos_weight(cfg.model_name, outcome.best_params, y_train)
    factory = make_factory(cfg.model_name, final_params, seed=cfg.seed)

    cv_block = cv_run(
        factory,
        train_df,
        feature_cols,
        n_splits=cfg.n_splits,
    )

    final_model = factory()
    start = time.perf_counter()
    final_model.fit(train_df[feature_cols].to_numpy(), y_train)
    train_time = time.perf_counter() - start
    start = time.perf_counter()
    _ = final_model.predict_proba(train_df[feature_cols].to_numpy()[:1024])
    inference_time = time.perf_counter() - start

    model_path = cfg.model_dir / "model.joblib"
    _persist_model(final_model, model_path)
    fi_path = feature_importance_path(cfg.artifacts_dir, cfg.stage, cfg.model_name)
    _persist_feature_importance(cfg.model_name, final_model, feature_cols, fi_path)

    rng = np.random.default_rng(cfg.seed)
    config_payload = _load_yaml(cfg.config_path)
    cfg_hash = _config_hash(config_payload)

    aoi_ids = sorted(aoi_test_df["aoi_id"].dropna().unique().tolist())
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    cfg.eval_dir.mkdir(parents=True, exist_ok=True)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    for aoi in aoi_ids:
        aoi_df = aoi_test_df[aoi_test_df["aoi_id"] == aoi]
        aoi_metrics = _aoi_metrics(final_model, aoi_df, feature_cols)

        x_aoi = aoi_df[feature_cols].to_numpy()
        if len(x_aoi) > cfg.shap_subsample:
            sample_idx = rng.choice(len(x_aoi), size=cfg.shap_subsample, replace=False)
            x_sample = x_aoi[sample_idx]
        else:
            x_sample = x_aoi
        shap_values = compute_shap_values(cfg.model_name, final_model, x_sample)
        shap_path: Path | None = shap_values_path(
            cfg.artifacts_dir, cfg.stage, cfg.model_name, aoi
        )
        if shap_values is not None and len(shap_values) > 0:
            shap_df = pd.DataFrame(np.asarray(shap_values), columns=feature_cols)
            shap_path.parent.mkdir(parents=True, exist_ok=True)
            shap_df.to_parquet(shap_path, index=False)
        else:
            shap_path = None

        report = {
            "stage": stage_slug(cfg.stage),
            "model": cfg.model_name,
            "aoi": aoi,
            "config_hash": cfg_hash,
            "best_params": outcome.best_params,
            "tuning": {
                "n_trials": outcome.n_trials,
                "best_value": outcome.best_value,
                "history_size": len(outcome.history),
            },
            "cv": cv_block,
            "aoi_test": aoi_metrics,
            "timing": {
                "train_time_seconds": train_time,
                "inference_time_seconds": inference_time,
            },
            "overfitting_flag": overfitting_flag(
                cv_block["aggregate"],
                metric=cfg.primary_metric,
                threshold=cfg.overfit_threshold,
            ),
            "artifacts": {
                "model_path": str(model_path),
                "feature_importance_path": str(fi_path),
                "shap_values_path": str(shap_path) if shap_path is not None else None,
            },
        }
        out_path = train_eval_path(
            cfg.eval_dir, cfg.stage, cfg.model_name, aoi, timestamp
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        logger.info("wrote %s", out_path)


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one model on one stage.")
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    cfg = _resolve_config(args.stage, args.model, args.seed)
    try:
        run_training(cfg)
    except Exception as exc:
        logger.exception("training failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
