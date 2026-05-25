# src/visualization/confusion.py
"""Confusion matrix figures for paper and audit."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from src.utils.logging import get_logger

logger = get_logger(__name__)


def render_confusion_matrix(
    y_true: np.ndarray,
    y_score: np.ndarray,
    out_path: Path,
    *,
    title: str = "",
    threshold: float = 0.5,
) -> Path:
    """Render a binary confusion matrix for AOI test predictions."""
    if len(y_true) == 0:
        logger.warning("Skipping confusion matrix: empty labels for %s", out_path)
        return out_path

    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    matrix = confusion_matrix(np.asarray(y_true).astype(int), y_pred, labels=[0, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(
        {
            "font.family": "serif",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Predicted no fire", "Predicted fire"])
        ax.set_yticks([0, 1], labels=["Observed no fire", "Observed fire"])
        ax.set_xlabel("Prediction")
        ax.set_ylabel("Observation")
        ax.set_title(title or "Confusion matrix")

        total = matrix.sum()
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                count = int(matrix[i, j])
                pct = 100.0 * count / total if total else 0.0
                color = "white" if count > matrix.max() / 2 else "black"
                ax.text(
                    j,
                    i,
                    f"{count}\n{pct:.1f}%",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=10,
                )

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Count")
        fig.tight_layout()
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    logger.info("wrote %s", out_path)
    return out_path


def render_confusion(eval_dir: Path, out_dir: Path) -> int:
    raise NotImplementedError


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    return render_confusion(args.eval_dir, args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
