# src/visualization/curves.py
"""Publication-grade Precision-Recall and ROC curves with bootstrap CI bands."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.legend import Legend
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.utils.logging import get_logger

logger = get_logger(__name__)

MODEL_STYLES: dict[str, tuple[str, str]] = {
    "logistic": ("#4c78a8", "Logistic Regression"),
    "random_forest": ("#59a14f", "Random Forest"),
    "xgboost": ("#e15759", "XGBoost"),
}


def _serif_rc() -> dict:
    return {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }


def _bootstrap_pr_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_resamples: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    recall_grid = np.linspace(0.0, 1.0, 200)
    precisions = np.zeros((n_resamples, len(recall_grid)))
    n = len(y_true)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            precisions[i, :] = np.nan
            continue
        p, r, _ = precision_recall_curve(y_true[idx], y_score[idx])
        order = np.argsort(r)
        precisions[i, :] = np.interp(recall_grid, r[order], p[order])
    lower = np.nanpercentile(precisions, 2.5, axis=0)
    upper = np.nanpercentile(precisions, 97.5, axis=0)
    return recall_grid, lower, upper


def _bootstrap_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_resamples: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    fpr_grid = np.linspace(0.0, 1.0, 200)
    tprs = np.zeros((n_resamples, len(fpr_grid)))
    n = len(y_true)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            tprs[i, :] = np.nan
            continue
        fpr, tpr, _ = roc_curve(y_true[idx], y_score[idx])
        tprs[i, :] = np.interp(fpr_grid, fpr, tpr)
    lower = np.nanpercentile(tprs, 2.5, axis=0)
    upper = np.nanpercentile(tprs, 97.5, axis=0)
    return fpr_grid, lower, upper


def render_pr_and_roc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    out_path: Path,
    *,
    title: str = "",
    seed: int = 42,
    n_bootstrap: int = 200,
) -> Path:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        logger.warning(
            "Skipping PR/ROC plot: insufficient class diversity for %s", out_path
        )
        return out_path

    pr_auc = float(average_precision_score(y_true, y_score))
    p, r, _ = precision_recall_curve(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = float(roc_auc_score(y_true, y_score))

    rg, p_lo, p_hi = _bootstrap_pr_curve(
        y_true, y_score, n_resamples=n_bootstrap, seed=seed
    )
    fg, t_lo, t_hi = _bootstrap_roc_curve(
        y_true, y_score, n_resamples=n_bootstrap, seed=seed
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_serif_rc()):
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.0))
        ax_pr, ax_roc = axes

        ax_pr.fill_between(
            rg, p_lo, p_hi, alpha=0.2, color="#1f77b4", label="95% bootstrap CI"
        )
        ax_pr.plot(
            r, p, color="#1f77b4", linewidth=2.0, label=f"PR (AP = {pr_auc:.3f})"
        )
        baseline = float((y_true == 1).mean())
        ax_pr.axhline(
            baseline,
            color="gray",
            linestyle="--",
            linewidth=1.0,
            label=f"baseline = {baseline:.3f}",
        )
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_xlim(0, 1)
        ax_pr.set_ylim(0, 1)

        ax_roc.fill_between(
            fg, t_lo, t_hi, alpha=0.2, color="#d62728", label="95% bootstrap CI"
        )
        ax_roc.plot(
            fpr, tpr, color="#d62728", linewidth=2.0, label=f"ROC (AUC = {auc:.3f})"
        )
        ax_roc.plot(
            [0, 1],
            [0, 1],
            color="gray",
            linestyle="--",
            linewidth=1.0,
            label="chance",
        )

        ax_roc.set_xlabel("False positive rate")
        ax_roc.set_ylabel("True positive rate")
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1)
        fig.subplots_adjust(
            left=0.07,
            right=0.99,
            bottom=0.30,
            top=0.90,
            wspace=0.28,
        )

        pr_handles, pr_labels = ax_pr.get_legend_handles_labels()
        leg_pr = Legend(
            fig,
            pr_handles,
            pr_labels,
            loc="center",
            bbox_to_anchor=(0.265, 0.10),
            bbox_transform=fig.transFigure,
            ncol=3,
            frameon=False,
        )
        fig.add_artist(leg_pr)

        roc_handles, roc_labels = ax_roc.get_legend_handles_labels()
        leg_roc = Legend(
            fig,
            roc_handles,
            roc_labels,
            loc="center",
            bbox_to_anchor=(0.76, 0.10),
            bbox_transform=fig.transFigure,
            ncol=2,
            frameon=False,
        )
        fig.add_artist(leg_roc)

        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path


def _plot_pr_multi_model(ax: Axes, series: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    baseline_drawn = False
    for model_name, (y_true, y_score) in series.items():
        y_true = np.asarray(y_true, dtype=int)
        y_score = np.asarray(y_score, dtype=float)
        if len(y_true) == 0 or len(np.unique(y_true)) < 2:
            logger.warning("Skipping model %s: insufficient class diversity", model_name)
            continue
        color, label = MODEL_STYLES.get(
            model_name, ("#333333", model_name.replace("_", " ").title())
        )
        pr_auc = float(average_precision_score(y_true, y_score))
        p, r, _ = precision_recall_curve(y_true, y_score)
        ax.plot(
            r,
            p,
            color=color,
            linewidth=2.0,
            label=f"{label} (AP = {pr_auc:.3f})",
        )
        if not baseline_drawn:
            baseline = float((y_true == 1).mean())
            ax.axhline(
                baseline,
                color="gray",
                linestyle="--",
                linewidth=1.0,
                label=f"baseline = {baseline:.3f}",
            )
            baseline_drawn = True
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def _plot_roc_multi_model(ax: Axes, series: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    for model_name, (y_true, y_score) in series.items():
        y_true = np.asarray(y_true, dtype=int)
        y_score = np.asarray(y_score, dtype=float)
        if len(y_true) == 0 or len(np.unique(y_true)) < 2:
            logger.warning("Skipping model %s: insufficient class diversity", model_name)
            continue
        color, label = MODEL_STYLES.get(
            model_name, ("#333333", model_name.replace("_", " ").title())
        )
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = float(roc_auc_score(y_true, y_score))
        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2.0,
            label=f"{label} (AUC = {auc:.3f})",
        )
    ax.plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle="--",
        linewidth=1.0,
        label="chance",
    )
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def _add_figure_legend(fig: plt.Figure, ax: Axes, *, ncol: int = 2) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.28, top=0.95)
    fig.add_artist(
        Legend(
            fig,
            handles,
            labels,
            loc="center",
            bbox_to_anchor=(0.5, 0.08),
            bbox_transform=fig.transFigure,
            ncol=ncol,
            frameon=False,
            fontsize=8,
        )
    )


def render_pr_multi_model(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    *,
    title: str = "",
) -> Path | None:
    """Overlay precision-recall curves for several models on one panel."""
    if not series:
        logger.warning("No model series provided; skipping %s", out_path)
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_serif_rc()):
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        _plot_pr_multi_model(ax, series)
        _add_figure_legend(fig, ax, ncol=2)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path


def render_roc_multi_model(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    *,
    title: str = "",
) -> Path | None:
    """Overlay ROC curves for several models on one panel."""
    if not series:
        logger.warning("No model series provided; skipping %s", out_path)
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_serif_rc()):
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        _plot_roc_multi_model(ax, series)
        _add_figure_legend(fig, ax, ncol=2)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path


def render_pr_and_roc_multi_model(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    *,
    title: str = "",
    seed: int = 42,
) -> Path | None:
    """Overlay PR and ROC curves for several models on one two-panel figure."""
    if not series:
        logger.warning("No model series provided; skipping %s", out_path)
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_serif_rc()):
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.0))
        ax_pr, ax_roc = axes
        _plot_pr_multi_model(ax_pr, series)
        _plot_roc_multi_model(ax_roc, series)
        fig.subplots_adjust(
            left=0.07,
            right=0.99,
            bottom=0.30,
            top=0.90,
            wspace=0.28,
        )
        pr_handles, pr_labels = ax_pr.get_legend_handles_labels()
        fig.add_artist(
            Legend(
                fig,
                pr_handles,
                pr_labels,
                loc="center",
                bbox_to_anchor=(0.265, 0.10),
                bbox_transform=fig.transFigure,
                ncol=2,
                frameon=False,
                fontsize=8,
            )
        )
        roc_handles, roc_labels = ax_roc.get_legend_handles_labels()
        fig.add_artist(
            Legend(
                fig,
                roc_handles,
                roc_labels,
                loc="center",
                bbox_to_anchor=(0.76, 0.10),
                bbox_transform=fig.transFigure,
                ncol=2,
                frameon=False,
                fontsize=8,
            )
        )
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render PR and ROC curves from one (y_true, y_score) parquet."
    )
    parser.add_argument("--scores-parquet", type=Path, required=True)
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--title", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    import pandas as pd

    df = pd.read_parquet(args.scores_parquet)
    render_pr_and_roc(
        df["y_true"].astype(int).to_numpy(),
        df["y_score"].astype(float).to_numpy(),
        out_path=args.out_path,
        title=args.title,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
