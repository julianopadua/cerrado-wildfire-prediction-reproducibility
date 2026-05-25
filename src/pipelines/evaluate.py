# src/pipelines/evaluate.py
"""CLI entry point for re-evaluation and figure generation from a persisted model.

Loads the model under `models/trained/stage{N}/<model>/model.joblib`, replays
the metrics on the dedicated AOI test parquet
(`data/processed/stage{N}_aoi_test.parquet`) without retuning, and renders
curves / SHAP / spatial figures into the canonical `reports/figures/<stage>/<model>/<aoi>/`
tree.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.evaluation.metrics import all_classification_metrics
from src.evaluation.shap_values import compute_shap_values
from src.preprocessing.ablation_builder import stage_feature_cols
from src.utils.logging import get_logger
from src.utils.output_paths import eval_path, figure_path, shap_values_path, stage_slug
from src.visualization import confusion, curves, shap_plots, spatial

logger = get_logger(__name__)


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "Makefile").exists() and (parent / "config" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _evaluate_aoi(model, aoi_df: pd.DataFrame, feature_cols: list[str]) -> dict:
    if aoi_df.empty:
        return {}
    y_score = model.predict_proba(aoi_df[feature_cols].to_numpy())[:, 1]
    y_true = aoi_df["label"].astype(int).to_numpy()
    block = dict(all_classification_metrics(y_true, y_score))
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    block["n_pos"] = n_pos
    block["n_neg"] = n_neg
    block["low_n_warning"] = n_pos < 10 or n_neg < 10
    return {
        "aoi_test": block,
        "y_true": y_true.tolist(),
        "y_score": y_score.tolist(),
    }


def run_evaluation(stage: int, model_name: str, seed: int) -> int:
    root = _project_root()
    payload = _load_yaml(root / "config" / "config.yaml")
    shap_subsample = int(
        (payload.get("modeling", {}).get("shap", {})).get("test_subsample", 5000)
    )
    aoi_key = f"stage{stage}_processed_path"
    if aoi_key not in payload["aoi_test"]:
        raise NotImplementedError(f"Stage {stage} AOI test path is not configured.")
    aoi_test_path = root / payload["aoi_test"][aoi_key]
    model_path = (
        root / "models" / "trained" / f"stage{stage}" / model_name / "model.joblib"
    )
    eval_dir = root / payload["paths"]["reports"] / "evaluations"
    fig_dir = root / payload["paths"]["reports"] / "figures"

    if not aoi_test_path.exists():
        raise FileNotFoundError(
            f"Missing {aoi_test_path}. Run `make sample-aoi-test`, "
            f"`make extract-test STAGE={stage}`, and `make preprocess-test STAGE={stage}`."
        )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing {model_path}. Run train STAGE={stage} MODEL={model_name}."
        )

    aoi_test_df = pd.read_parquet(aoi_test_path)
    feature_cols = list(stage_feature_cols(stage))
    model = joblib.load(model_path)
    rng = np.random.default_rng(seed)

    aoi_ids = sorted(aoi_test_df["aoi_id"].dropna().unique().tolist())
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    eval_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    for aoi in aoi_ids:
        aoi_df = aoi_test_df[aoi_test_df["aoi_id"] == aoi]
        report = _evaluate_aoi(model, aoi_df, feature_cols)
        if not report:
            continue
        curves.render_pr_and_roc(
            np.array(report["y_true"]),
            np.array(report["y_score"]),
            out_path=figure_path(fig_dir, stage, model_name, aoi, "curves"),
            title=f"Stage {stage} | {model_name} | {aoi}",
            seed=seed,
        )
        confusion.render_confusion_matrix(
            np.array(report["y_true"]),
            np.array(report["y_score"]),
            out_path=figure_path(fig_dir, stage, model_name, aoi, "confusion"),
            title=f"Stage {stage} | {model_name} | {aoi}",
        )

        shap_path = shap_values_path(
            root / "models" / "artifacts", stage, model_name, aoi
        )
        if not shap_path.exists():
            x_aoi = aoi_df[feature_cols].to_numpy()
            if len(x_aoi) > shap_subsample:
                sample_idx = rng.choice(len(x_aoi), size=shap_subsample, replace=False)
                x_sample = x_aoi[sample_idx]
            else:
                x_sample = x_aoi
            shap_values = compute_shap_values(model_name, model, x_sample)
            if shap_values is not None and len(shap_values) > 0:
                shap_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(shap_values, columns=feature_cols).to_parquet(
                    shap_path, index=False
                )
                logger.info("wrote %s", shap_path)

        shap_plots.render_summary(
            stage=stage,
            model_name=model_name,
            aoi=aoi,
            artifacts_dir=root / "models" / "artifacts",
            feature_cols=feature_cols,
            out_path=figure_path(fig_dir, stage, model_name, aoi, "shap"),
        )
        spatial.render_aoi_probability_map(
            stage=stage,
            model_name=model_name,
            aoi_id=aoi,
            stage_df=aoi_test_df,
            model=model,
            feature_cols=feature_cols,
            config_payload=payload,
            out_path=figure_path(fig_dir, stage, model_name, aoi, "spatial"),
            point_out_path=figure_path(fig_dir, stage, model_name, aoi, "spatial_points"),
        )

        path = eval_path(eval_dir, stage, model_name, aoi, timestamp)
        compact = {
            "stage": stage_slug(stage),
            "model": model_name,
            "aoi": aoi,
            "aoi_test": report["aoi_test"],
            "regenerated_at": timestamp,
            "artifacts": {
                "model_path": str(model_path),
                "shap_values_path": str(shap_path) if shap_path.exists() else None,
                "curves_path": str(
                    figure_path(fig_dir, stage, model_name, aoi, "curves")
                ),
                "confusion_path": str(
                    figure_path(fig_dir, stage, model_name, aoi, "confusion")
                ),
                "shap_summary_path": str(
                    figure_path(fig_dir, stage, model_name, aoi, "shap")
                ),
                "spatial_map_path": str(
                    figure_path(fig_dir, stage, model_name, aoi, "spatial")
                ),
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(compact, indent=2, default=str), encoding="utf-8")
        logger.info("wrote %s", path)
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Re-evaluate a persisted stage model and regenerate figures."
    )
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        return run_evaluation(args.stage, args.model, args.seed)
    except Exception as exc:
        logger.exception("evaluate failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
