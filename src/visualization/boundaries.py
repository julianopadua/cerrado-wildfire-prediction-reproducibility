# src/visualization/boundaries.py
"""Static publication-quality plot of a state-by-biome spatial mask.

Renders the full state polygon as a neutral background and the intersected
biome region as a highlighted overlay. The output is a clean academic figure
with no axes, no ticks, and no spines, matching the style of the regional
context maps used by the reproducibility workflow.

This module exposes a single reusable function so scripts and pipeline
scripts both call the same code path. Keep parameters explicit; never read
configuration here (callers compose the config).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def plot_state_biome_mask(
    state: gpd.GeoDataFrame,
    mask: gpd.GeoDataFrame,
    *,
    state_label: str,
    biome_label: str,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (8.0, 8.0),
    state_facecolor: str = "#f0f0f0",
    state_edgecolor: str = "#404040",
    state_linewidth: float = 1.2,
    mask_facecolor: str = "#2ca25f",
    mask_edgecolor: str = "#005824",
    mask_linewidth: float = 0.8,
    mask_alpha: float = 0.75,
    title: Optional[str] = None,
) -> tuple[Figure, Axes]:
    """Plot the state outline as background and the mask as a highlighted overlay.

    Both inputs must already share the same CRS. The function does not reproject;
    the caller decides whether to render in geographic or projected coordinates
    (use a metric CRS for closeups so a future scale bar is meaningful).
    """
    if state.crs is None or mask.crs is None:
        raise ValueError("Both state and mask must have a CRS set.")
    if state.crs != mask.crs:
        raise ValueError(
            f"State CRS ({state.crs}) and mask CRS ({mask.crs}) differ. "
            f"Reproject before plotting."
        )

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    state.plot(
        ax=ax,
        facecolor=state_facecolor,
        edgecolor=state_edgecolor,
        linewidth=state_linewidth,
    )
    mask.plot(
        ax=ax,
        facecolor=mask_facecolor,
        edgecolor=mask_edgecolor,
        linewidth=mask_linewidth,
        alpha=mask_alpha,
        label=biome_label,
    )

    minx, miny, maxx, maxy = state.total_bounds
    pad_x = 0.02 * (maxx - minx)
    pad_y = 0.02 * (maxy - miny)
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.set_aspect("equal")

    ax.set_axis_off()
    for spine in ax.spines.values():
        spine.set_visible(False)

    if title is not None:
        ax.set_title(title, fontsize=12)

    handles = [
        plt.Rectangle(
            (0, 0), 1, 1, facecolor=state_facecolor, edgecolor=state_edgecolor
        ),
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=mask_facecolor,
            edgecolor=mask_edgecolor,
            alpha=mask_alpha,
        ),
    ]
    labels = [state_label, biome_label]
    ax.legend(handles, labels, loc="lower right", frameon=True, fontsize=9)

    return fig, ax


def save_figure(fig: Figure, path: Path, *, dpi: int = 300) -> Path:
    """Save the figure to the requested path, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
