# src/visualization/shap_plots.py
"""SHAP summary plots for Stage 1 (and forward-compatible).

Loads the SHAP values parquet emitted by `src.pipelines.train` and renders a
publication-style summary (beeswarm + global mean magnitude) for the AOI test
set. Uses a deterministic subsample (seeded) when the SHAP parquet is too
large for a clean plot.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from src.utils.logging import get_logger
from src.utils.output_paths import shap_values_path

logger = get_logger(__name__)

MAX_DOTS = 5000


def render_summary(
    *,
    stage: int,
    model_name: str,
    feature_cols: list[str],
    out_path: Path,
    seed: int = 42,
    aoi: str | None = None,
    artifacts_dir: Path | None = None,
    shap_path: Path | None = None,
    title: str | None = None,
) -> Path | None:
    if shap_path is None:
        if artifacts_dir is None or aoi is None:
            raise ValueError("Provide shap_path or both artifacts_dir and aoi.")
        shap_path = shap_values_path(artifacts_dir, stage, model_name, aoi)
    if not shap_path.exists():
        logger.warning("SHAP parquet missing: %s; skipping figure.", shap_path)
        return None
    shap_df = pd.read_parquet(shap_path)
    if shap_df.empty:
        logger.warning("Empty SHAP parquet: %s; skipping figure.", shap_path)
        return None
    feats = [c for c in feature_cols if c in shap_df.columns]
    if not feats:
        logger.warning("No feature columns found in SHAP parquet for %s.", aoi)
        return None

    rng = np.random.default_rng(seed)
    if len(shap_df) > MAX_DOTS:
        idx = rng.choice(len(shap_df), size=MAX_DOTS, replace=False)
        shap_subset = shap_df.iloc[idx][feats]
    else:
        shap_subset = shap_df[feats]

    mean_abs = shap_subset.abs().mean().sort_values(ascending=True)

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
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))
        ax_bar, ax_swarm = axes

        ax_bar.barh(mean_abs.index, mean_abs.values, color="#1f77b4")
        ax_bar.set_xlabel("Mean |SHAP value|")
        ax_bar.grid(axis="x", alpha=0.3)

        order = mean_abs.index.tolist()
        stacked = shap_subset[feats].to_numpy(dtype=float).ravel()
        vlim = float(np.nanpercentile(np.abs(stacked), 99.0))
        if not np.isfinite(vlim) or vlim <= 0:
            vlim = float(np.nanmax(np.abs(stacked))) or 1e-6
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-vlim, vmax=vlim)

        for i, feat in enumerate(order):
            values = shap_subset[feat].to_numpy()
            jitter = rng.normal(0, 0.08, size=len(values))
            ax_swarm.scatter(
                values,
                np.full_like(values, i, dtype=float) + jitter,
                s=8,
                alpha=0.55,
                c=values,
                cmap="coolwarm",
                norm=norm,
            )
        ax_swarm.set_yticks(range(len(order)))
        ax_swarm.set_yticklabels(order)
        ax_swarm.set_xlabel("SHAP value")
        ax_swarm.axvline(0.0, color="gray", linewidth=0.8)
        ax_swarm.grid(axis="x", alpha=0.3)

        sm = ScalarMappable(norm=norm, cmap="coolwarm")
        sm.set_array([])
        fig.colorbar(sm, ax=ax_swarm, fraction=0.05, pad=0.14, label="SHAP value")

        fig.tight_layout(rect=[0, 0, 0.92, 1.0])
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path
