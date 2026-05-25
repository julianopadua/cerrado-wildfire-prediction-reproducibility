# src/visualization/feature_importance_plots.py
"""Bar charts for model-native global feature importance from training."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.utils.logging import get_logger
from src.utils.output_paths import feature_importance_path

logger = get_logger(__name__)


def render_global_importance(
    *,
    stage: int,
    model_name: str,
    artifacts_dir: Path,
    out_path: Path,
    title: str | None = None,
    top_n: int = 25,
) -> Path | None:
    """Plot ``feature_importance.parquet`` emitted by ``src.pipelines.train``."""
    fi_path = feature_importance_path(artifacts_dir, stage, model_name)
    if not fi_path.exists():
        logger.warning("Feature importance parquet missing: %s", fi_path)
        return None
    fi_df = pd.read_parquet(fi_path)
    if fi_df.empty or "feature" not in fi_df.columns or "importance" not in fi_df.columns:
        logger.warning("Invalid feature importance parquet: %s", fi_path)
        return None

    plot_df = (
        fi_df.sort_values("importance", ascending=True)
        .tail(min(top_n, len(fi_df)))
        .copy()
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {
            "font.family": "serif",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, ax = plt.subplots(figsize=(8.0, max(4.0, 0.28 * len(plot_df))))
        ax.barh(plot_df["feature"], plot_df["importance"], color="#1f77b4")
        ax.set_xlabel("Importance (model-native)")
        ax.set_title(
            title
            or f"Stage {stage} | {model_name} | global training fit"
        )
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path
