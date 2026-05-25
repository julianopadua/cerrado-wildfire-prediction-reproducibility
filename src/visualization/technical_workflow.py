# src/visualization/technical_workflow.py
"""Render the end-to-end technical workflow diagram for the paper."""

from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Box:
    """One labeled workflow box in axes coordinates."""

    key: str
    x: float
    y: float
    w: float
    h: float
    text: str
    facecolor: str
    edgecolor: str
    fontsize: float = 8.0
    rounded: bool = True
    text_color: str = "#202124"
    weight: str = "regular"

    @property
    def left(self) -> tuple[float, float]:
        return (self.x, self.y + self.h / 2.0)

    @property
    def right(self) -> tuple[float, float]:
        return (self.x + self.w, self.y + self.h / 2.0)

    @property
    def top(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h)

    @property
    def bottom(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y)


@dataclass(frozen=True)
class Band:
    """One modular workflow band."""

    title: str
    subtitle: str
    x: float
    y: float
    w: float
    h: float
    facecolor: str
    accent: str


PALETTE = {
    "ink": "#202124",
    "muted": "#5f6368",
    "line": "#374151",
    "sample_bg": "#d9e8f8",
    "sample_accent": "#3d8fc9",
    "feature_bg": "#f7d7d1",
    "feature_accent": "#d94a2b",
    "ablation_bg": "#efe0f2",
    "ablation_accent": "#9b3f83",
    "model_bg": "#dcefd7",
    "model_accent": "#2f7d32",
    "audit_bg": "#fff3cd",
    "audit_accent": "#b7791f",
    "white": "#ffffff",
}


def _wrap(text: str, width: int) -> str:
    lines: list[str] = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            lines.append("")
            continue
        lines.extend(textwrap.wrap(raw_line, width=width, break_long_words=False))
    return "\n".join(lines)


def _add_band(ax: Axes, band: Band) -> None:
    ax.add_patch(
        Rectangle(
            (band.x, band.y),
            band.w,
            band.h,
            facecolor=band.facecolor,
            edgecolor="#2f3437",
            linewidth=0.9,
            zorder=0,
        )
    )
    ax.add_patch(
        Rectangle(
            (band.x, band.y + band.h - 0.075),
            band.w,
            0.075,
            facecolor=band.accent,
            edgecolor=band.accent,
            linewidth=0.0,
            zorder=1,
        )
    )
    ax.text(
        band.x + 0.014,
        band.y + band.h - 0.028,
        band.title,
        ha="left",
        va="center",
        color="white",
        fontsize=10.5,
        fontweight="bold",
        fontfamily="DejaVu Sans",
        zorder=3,
    )
    ax.text(
        band.x + 0.014,
        band.y + band.h - 0.061,
        band.subtitle,
        ha="left",
        va="center",
        color="white",
        fontsize=7.4,
        fontfamily="DejaVu Sans",
        zorder=3,
    )


def _add_box(ax: Axes, box: Box, wrap_width: int = 21) -> None:
    boxstyle = "round,pad=0.006,rounding_size=0.012" if box.rounded else "square,pad=0.0"
    ax.add_patch(
        FancyBboxPatch(
            (box.x, box.y),
            box.w,
            box.h,
            boxstyle=boxstyle,
            facecolor=box.facecolor,
            edgecolor=box.edgecolor,
            linewidth=1.0,
            zorder=4,
        )
    )
    ax.text(
        box.x + box.w / 2.0,
        box.y + box.h / 2.0,
        _wrap(box.text, wrap_width),
        ha="center",
        va="center",
        color=box.text_color,
        fontsize=box.fontsize,
        fontweight=box.weight,
        fontfamily="DejaVu Sans",
        linespacing=1.16,
        zorder=5,
    )


def _arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#374151",
    rad: float = 0.0,
    linewidth: float = 1.2,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=linewidth,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=4,
            shrinkB=4,
            zorder=6,
        )
    )


def _orthogonal_arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    via_x: float,
    color: str = "#374151",
    linewidth: float = 1.2,
) -> None:
    ax.plot(
        [start[0], via_x],
        [start[1], start[1]],
        color=color,
        linewidth=linewidth,
        zorder=6,
    )
    ax.plot(
        [via_x, via_x],
        [start[1], end[1]],
        color=color,
        linewidth=linewidth,
        zorder=6,
    )
    _arrow(ax, (via_x, end[1]), end, color=color, linewidth=linewidth)


def _add_column_flow(ax: Axes, boxes: list[Box], color: str) -> None:
    for first, second in zip(boxes, boxes[1:]):
        _arrow(ax, first.bottom, second.top, color=color)


def build_technical_workflow_figure() -> Figure:
    """Build the workflow figure without writing it to disk."""
    fig, ax = plt.subplots(figsize=(16.8, 9.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    bands = [
        Band(
            "1. Sample construction",
            "labels, exclusions, and held-out AOIs",
            0.02,
            0.16,
            0.225,
            0.80,
            PALETTE["sample_bg"],
            PALETTE["sample_accent"],
        ),
        Band(
            "2. Covariate extraction",
            "Google Earth Engine plus local memory",
            0.265,
            0.16,
            0.225,
            0.80,
            PALETTE["feature_bg"],
            PALETTE["feature_accent"],
        ),
        Band(
            "3. Progressive ablation",
            "strictly nested feature families",
            0.51,
            0.16,
            0.225,
            0.80,
            PALETTE["ablation_bg"],
            PALETTE["ablation_accent"],
        ),
        Band(
            "4. Modeling and outputs",
            "validation, AOI tests, and explanation",
            0.755,
            0.16,
            0.225,
            0.80,
            PALETTE["model_bg"],
            PALETTE["model_accent"],
        ),
    ]
    for band in bands:
        _add_band(ax, band)

    sample_boxes = [
        Box(
            "sources",
            0.04,
            0.775,
            0.185,
            0.075,
            "Data sources\nBDQueimadas, IBGE Cerrado-MG, IDE-Sisema UC + ZA, MapBiomas C9",
            "#ffffff",
            PALETTE["sample_accent"],
            7.0,
            rounded=False,
            weight="bold",
        ),
        Box(
            "phase1a",
            0.045,
            0.64,
            0.175,
            0.085,
            "Phase 1a positives\nunique daily detections, Cerrado-MG mask, dynamic land-cover filter, 3 km / 3 day merge, dry season",
            "#eef6ff",
            PALETTE["sample_accent"],
            6.7,
        ),
        Box(
            "phase1b",
            0.045,
            0.51,
            0.175,
            0.075,
            "Phase 1b training negatives\nrule-bound pseudo absences outside UC + ZA holdout",
            "#eef6ff",
            PALETTE["sample_accent"],
            7.1,
        ),
        Box(
            "phase1c",
            0.045,
            0.38,
            0.175,
            0.075,
            "Phase 1c AOI test\nall AOI positives plus 1:100 pseudo absences inside UC + ZA",
            "#eef6ff",
            PALETTE["sample_accent"],
            7.1,
        ),
        Box(
            "sample_tables",
            0.045,
            0.235,
            0.175,
            0.075,
            "Fixed sample tables\ntraining base and AOI test point set",
            "#ffffff",
            PALETTE["sample_accent"],
            7.4,
            weight="bold",
        ),
    ]

    feature_boxes = [
        Box(
            "gee_sources",
            0.285,
            0.775,
            0.185,
            0.075,
            "Feature sources\nERA5-Land, MODIS NDVI / NDWI / LST, SRTM, ESA WorldCover",
            "#ffffff",
            PALETTE["feature_accent"],
            7.0,
            rounded=False,
            weight="bold",
        ),
        Box(
            "stage_extract",
            0.29,
            0.64,
            0.175,
            0.085,
            "Per-stage GEE sampling\nsampleRegions by point-date, date shards, source-specific MODIS fallback",
            "#fff4f1",
            PALETTE["feature_accent"],
            6.9,
        ),
        Box(
            "history",
            0.29,
            0.51,
            0.175,
            0.075,
            "Stage 4 history windows\ntrailing observations for causal EWMA features",
            "#fff4f1",
            PALETTE["feature_accent"],
            7.1,
        ),
        Box(
            "merge",
            0.29,
            0.38,
            0.175,
            0.075,
            "Merge labels and covariates\n(date, sample_id, spatial_unit_id)",
            "#fff4f1",
            PALETTE["feature_accent"],
            7.1,
        ),
        Box(
            "raw_tables",
            0.29,
            0.235,
            0.175,
            0.075,
            "Raw and processed inputs\ntrain and AOI test parquet files",
            "#ffffff",
            PALETTE["feature_accent"],
            7.4,
            weight="bold",
        ),
    ]

    ablation_boxes = [
        Box(
            "stage1",
            0.53,
            0.765,
            0.182,
            0.065,
            "Stage 1 atmospheric\nT, RH, wind, precipitation, day-of-year",
            "#fff7fd",
            PALETTE["ablation_accent"],
            7.0,
        ),
        Box(
            "stage2",
            0.53,
            0.655,
            0.182,
            0.065,
            "Stage 2 surface\nStage 1 plus NDVI, NDWI, LST",
            "#fff7fd",
            PALETTE["ablation_accent"],
            7.0,
        ),
        Box(
            "stage3",
            0.53,
            0.545,
            0.182,
            0.065,
            "Stage 3 static spatial\nStage 2 plus slope, aspect, built-up proximity",
            "#fff7fd",
            PALETTE["ablation_accent"],
            7.0,
        ),
        Box(
            "stage4",
            0.53,
            0.435,
            0.182,
            0.065,
            "Stage 4 temporal memory\nStage 3 plus causal EWMA lags",
            "#fff7fd",
            PALETTE["ablation_accent"],
            7.0,
        ),
        Box(
            "invariants",
            0.53,
            0.32,
            0.182,
            0.075,
            "Ablation invariants\nsame rows, dates, labels, keys, and fixed AOI identity",
            "#ffffff",
            PALETTE["ablation_accent"],
            7.1,
            weight="bold",
        ),
        Box(
            "stage_tables",
            0.53,
            0.235,
            0.182,
            0.055,
            "stage1..stage4 train and AOI test tables",
            "#ffffff",
            PALETTE["ablation_accent"],
            7.0,
            rounded=False,
        ),
    ]

    model_boxes = [
        Box(
            "split_tune",
            0.775,
            0.765,
            0.185,
            0.065,
            "Temporal validation\n5-fold TimeSeriesSplit and tuned hyperparameters",
            "#f4fbf1",
            PALETTE["model_accent"],
            7.0,
        ),
        Box(
            "models",
            0.775,
            0.635,
            0.185,
            0.075,
            "Model triad\nLogistic Regression, Random Forest, XGBoost",
            "#f4fbf1",
            PALETTE["model_accent"],
            7.3,
            weight="bold",
        ),
        Box(
            "aoi_eval",
            0.775,
            0.505,
            0.185,
            0.075,
            "Independent AOI scoring\nPau Furado and Serra do Cabral UC + ZA",
            "#f4fbf1",
            PALETTE["model_accent"],
            7.1,
        ),
        Box(
            "metrics",
            0.775,
            0.375,
            0.185,
            0.075,
            "Metrics and audit\nPR-AUC primary, ROC-AUC, F1, Brier, overfitting flag",
            "#f4fbf1",
            PALETTE["model_accent"],
            7.0,
        ),
        Box(
            "outputs",
            0.775,
            0.235,
            0.185,
            0.075,
            "Artifacts\nJSON reports, metric trends, curves, SHAP, daily probability maps",
            "#ffffff",
            PALETTE["model_accent"],
            7.1,
            weight="bold",
        ),
    ]

    all_columns = [sample_boxes, feature_boxes, ablation_boxes, model_boxes]
    for boxes in all_columns:
        for box in boxes:
            _add_box(ax, box)

    _add_column_flow(ax, sample_boxes, PALETTE["sample_accent"])
    _add_column_flow(ax, feature_boxes, PALETTE["feature_accent"])
    _add_column_flow(ax, ablation_boxes[:4], PALETTE["ablation_accent"])
    _arrow(ax, ablation_boxes[3].bottom, ablation_boxes[4].top, color=PALETTE["ablation_accent"])
    _arrow(ax, ablation_boxes[4].bottom, ablation_boxes[5].top, color=PALETTE["ablation_accent"])
    _add_column_flow(ax, model_boxes, PALETTE["model_accent"])

    _arrow(ax, sample_boxes[-1].right, feature_boxes[-1].left, color=PALETTE["line"])
    _arrow(ax, feature_boxes[-1].right, ablation_boxes[-1].left, color=PALETTE["line"])
    _orthogonal_arrow(
        ax,
        ablation_boxes[-1].right,
        model_boxes[0].left,
        via_x=0.745,
        color=PALETTE["line"],
    )

    audit = Box(
        "audit",
        0.12,
        0.055,
        0.76,
        0.075,
        "Makefile entry points and gatekeeper audits keep the workflow reproducible: refine-positives, sample-absences, sample-aoi-test, extract, preprocess, audit-all, train, evaluate, report.",
        PALETTE["audit_bg"],
        PALETTE["audit_accent"],
        7.6,
        rounded=True,
        weight="bold",
    )
    _add_box(ax, audit, wrap_width=118)

    ax.text(
        0.02,
        0.015,
        "UC = Conservation Unit. ZA = official buffer zone. AOI = area of interest. EWMA = exponentially weighted moving average.",
        ha="left",
        va="bottom",
        fontsize=7.2,
        color=PALETTE["muted"],
        fontfamily="DejaVu Sans",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.02)
    return fig


def render_technical_workflow(
    out: Path,
    *,
    paper_out: Path | None = None,
    pdf_out: Path | None = None,
    paper_pdf_out: Path | None = None,
    svg_out: Path | None = None,
    dpi: int = 300,
) -> list[Path]:
    """Render the workflow diagram to one or more output paths."""
    fig = build_technical_workflow_figure()
    written: list[Path] = []
    for path in [out, paper_out, pdf_out, paper_pdf_out, svg_out]:
        if path is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        save_kwargs = {"bbox_inches": "tight"}
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            save_kwargs["dpi"] = dpi
        fig.savefig(path, **save_kwargs)
        written.append(path)
        logger.info("Wrote technical workflow diagram to %s", path)
    plt.close(fig)
    return written


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render the technical workflow diagram for the Cerrado paper."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/figures/technical_workflow.png"),
        help="Main PNG output path.",
    )
    parser.add_argument(
        "--paper-out",
        type=Path,
        default=Path("reports/figures/technical_workflow.png"),
        help="Paper-local PNG copy used by LaTeX.",
    )
    parser.add_argument(
        "--pdf-out",
        type=Path,
        default=Path("reports/figures/technical_workflow.pdf"),
        help="Report PDF output path.",
    )
    parser.add_argument(
        "--paper-pdf-out",
        type=Path,
        default=Path("reports/figures/technical_workflow.pdf"),
        help="Paper-local vector PDF copy used by LaTeX.",
    )
    parser.add_argument(
        "--svg-out",
        type=Path,
        default=Path("reports/figures/technical_workflow.svg"),
        help="Optional SVG output path.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Raster output DPI.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    render_technical_workflow(
        args.out,
        paper_out=args.paper_out,
        pdf_out=args.pdf_out,
        paper_pdf_out=args.paper_pdf_out,
        svg_out=args.svg_out,
        dpi=args.dpi,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
