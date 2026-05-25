# src/visualization/eda_cartography.py
"""Publication-style cartographic helpers for Phase 1a EDA maps.

Clip raster overlays to the study-area polygon, draw study-area fills, minimal
north arrows, and segmented scale bars. Used by `eda_positives` for Map 2 and Map 3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import geopandas as gpd
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Patch, Polygon, Rectangle, Wedge
from matplotlib.ticker import MaxNLocator

from src.visualization.study_area import StudyAreaPalette, _deg_formatter

_DEFAULT_COMPASS_ROSE_PATH = (
    Path(__file__).resolve().parents[2] / "compass-rose-png-7.png"
)


def eda_serif_rcparams() -> dict[str, Any]:
    """Matplotlib rcParams for serif map typography with sensible fallbacks."""
    return {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Liberation Serif", "Times New Roman", "Times"],
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 9,
        "legend.title_fontsize": 10,
    }


def _nice_scalebar_km(raw_km: float) -> float:
    if raw_km <= 0:
        return 0.0
    exponent = np.floor(np.log10(raw_km))
    base = 10**exponent
    for multiplier in (5, 2, 1):
        candidate = multiplier * base
        if candidate <= raw_km:
            return float(candidate)
    return float(base / 2)


def set_axes_geographic_publication(
    ax: Axes,
    bounds: tuple[float, float, float, float],
    *,
    palette: StudyAreaPalette,
    pad_frac: float = 0.04,
    n_ticks: int = 4,
) -> None:
    """Geographic extent, degree ticks, thin neatline; white axis face."""
    minx, miny, maxx, maxy = bounds
    pad_x = pad_frac * (maxx - minx)
    pad_y = pad_frac * (maxy - miny)
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.set_aspect("equal")

    ax.xaxis.set_major_locator(MaxNLocator(n_ticks))
    ax.yaxis.set_major_locator(MaxNLocator(n_ticks))
    ax.xaxis.set_major_formatter(_deg_formatter("lon"))
    ax.yaxis.set_major_formatter(_deg_formatter("lat"))
    ax.tick_params(labelsize=palette.tick_fontsize, length=2)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#222222")
        spine.set_linewidth(0.9)

    ax.set_facecolor("#ffffff")


def clip_raster_to_mask_geometry(raster_xds, mask_gdf: gpd.GeoDataFrame):
    """Clip an rioxarray DataArray to the first CRS-aligned mask geometry."""
    mask_proj = mask_gdf.to_crs(raster_xds.rio.crs)
    geoms = mask_proj.geometry.values
    return raster_xds.rio.clip(geoms, mask_proj.crs, drop=False)


def draw_hatched_study_area(
    ax: Axes,
    mask_gdf: gpd.GeoDataFrame,
    *,
    facecolor: str = "#e8f5e9",
    edgecolor: str = "#1b4332",
    linewidth: float = 0.9,
    hatch: str = "///",
    zorder: float = 2,
) -> None:
    """Green hatched fill for the AOI polygon (under raster overlays)."""
    mask_gdf.plot(
        ax=ax,
        facecolor=facecolor,
        edgecolor="none",
        hatch=hatch,
        alpha=1.0,
        zorder=zorder,
        linewidth=0.0,
    )


def draw_solid_study_area(
    ax: Axes,
    mask_gdf: gpd.GeoDataFrame,
    *,
    facecolor: str = "#e8f5e9",
    edgecolor: str = "none",
    linewidth: float = 0.0,
    zorder: float = 2,
) -> None:
    """Solid light-green fill for the AOI (no hatch)."""
    mask_gdf.plot(
        ax=ax,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        alpha=1.0,
        zorder=zorder,
    )


def draw_admin_outline(
    ax: Axes,
    mask_gdf: gpd.GeoDataFrame,
    *,
    edgecolor: str = "#111111",
    linewidth: float = 1.0,
    zorder: float = 10,
) -> None:
    mask_gdf.boundary.plot(ax=ax, color=edgecolor, linewidth=linewidth, zorder=zorder)


def draw_clipped_exclusion_overlay(
    ax: Axes,
    clipped_raster,
    *,
    excluded_classes: list[int],
    overlay_color: str = "#e5989b",
    alpha: float = 0.65,
    zorder: float = 4,
) -> Optional[tuple[float, float, float, float]]:
    """Plot excluded-class pixels from a clipped single-band raster."""
    arr = (
        clipped_raster.isel({clipped_raster.dims[0]: 0}).values
        if clipped_raster.ndim == 3
        else clipped_raster.values
    )
    valid = np.isfinite(arr)
    excluded = np.isin(arr, excluded_classes) & valid
    rgba = np.ones((*arr.shape, 4), dtype=np.float32)
    rgba[..., :3] = np.array(mcolors.to_rgb(overlay_color), dtype=np.float32)
    rgba[..., 3] = 0.0
    rgba[excluded, 3] = alpha

    try:
        bounds = clipped_raster.rio.bounds()
        left, bottom, right, top = bounds
    except Exception:
        return None
    extent = (float(left), float(right), float(bottom), float(top))

    ax.imshow(
        rgba, extent=extent, origin="upper", interpolation="nearest", zorder=zorder
    )
    return extent


def add_compass_rose(
    ax: Axes,
    *,
    cx: float = 0.93,
    cy: float = 0.90,
    zoom: float = 0.13,
    compass_path: Path | str | None = None,
    zorder: int = 24,
) -> None:
    """Draw the project compass rose PNG in axes fraction coordinates."""
    path = (
        Path(compass_path) if compass_path is not None else _DEFAULT_COMPASS_ROSE_PATH
    )
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    if not path.exists():
        return
    image = plt.imread(path)
    artist = OffsetImage(image, zoom=zoom)
    box = AnnotationBbox(
        artist,
        (cx, cy),
        xycoords=ax.transAxes,
        frameon=False,
        box_alignment=(0.5, 0.5),
        pad=0,
        zorder=zorder,
    )
    ax.add_artist(box)


def add_minimal_north_arrow(
    ax: Axes,
    *,
    palette: StudyAreaPalette,
    cx: float = 0.93,
    cy: float = 0.90,
    size: float = 0.035,
) -> None:
    """Draw the default compass rose, falling back to a simple vector arrow."""
    if _DEFAULT_COMPASS_ROSE_PATH.exists():
        add_compass_rose(ax, cx=cx, cy=cy, zoom=size * 3.4)
        return

    tr = ax.transAxes
    tip_y = cy + size
    base_y = cy - size * 0.35
    half_w = size * 0.42
    poly = Polygon(
        [(cx, tip_y), (cx - half_w, base_y), (cx + half_w, base_y)],
        closed=True,
        transform=tr,
        facecolor="#1a1a1a",
        edgecolor="#1a1a1a",
        linewidth=0.6,
        zorder=22,
    )
    ax.add_patch(poly)
    ax.text(
        cx,
        tip_y + size * 0.35,
        "N",
        transform=tr,
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        fontfamily="serif",
        color=palette.neatline_color,
        zorder=23,
    )


def add_wind_rose(
    ax: Axes, *, palette: StudyAreaPalette, size_frac: float = 0.07
) -> None:
    """Four-point wind rose with alternating wedges (axes fraction coordinates)."""
    cx, cy = 0.90, 0.88
    tr = ax.transAxes
    colors_alt = ("#d9d9d9", "#ffffff")

    def wedge(theta1: float, theta2: float, color: str) -> Wedge:
        return Wedge(
            (cx, cy),
            size_frac,
            theta1,
            theta2,
            transform=tr,
            facecolor=color,
            edgecolor=palette.neatline_color,
            linewidth=0.8,
            zorder=20,
        )

    ax.add_patch(wedge(45, 135, colors_alt[0]))
    ax.add_patch(wedge(135, 225, colors_alt[1]))
    ax.add_patch(wedge(225, 315, colors_alt[0]))
    ax.add_patch(wedge(-45, 45, colors_alt[1]))

    labels = [
        ("N", cx, cy + size_frac * 1.15),
        ("E", cx + size_frac * 1.15, cy),
        ("S", cx, cy - size_frac * 1.15),
        ("W", cx - size_frac * 1.15, cy),
    ]
    for txt, fx, fy in labels:
        ax.text(
            fx,
            fy,
            txt,
            transform=tr,
            ha="center",
            va="center",
            fontsize=9,
            fontfamily="serif",
            color=palette.neatline_color,
            zorder=21,
        )


def add_segmented_scalebar_km(
    ax: Axes,
    *,
    palette: StudyAreaPalette,
    length_fraction: float = 0.2,
    y_frac: float = 0.028,
    x0_frac: float = 0.70,
    n_segments: int = 4,
    bar_height_frac: float = 0.014,
    use_axes_coords: bool = False,
    axes_y_bottom: float = 0.055,
    axes_x_right: float = 0.985,
    axes_bar_height: float = 0.012,
    axes_x_left_min: float = 0.50,
) -> None:
    """Alternating black and white segments with a single outer border.

    Default placement uses data coordinates (bottom band of the map). Set
    ``use_axes_coords=True`` to draw in axes fraction space, e.g. bottom-right
    aligned with an inset elevation colourbar at ``axes_y_bottom``.
    """
    del palette
    minx, maxx = ax.get_xlim()
    miny, maxy = ax.get_ylim()
    mid_lat = 0.5 * (miny + maxy)
    km_per_deg_lon = max(111.32 * np.cos(np.deg2rad(mid_lat)), 1e-6)
    map_width_km = abs(maxx - minx) * km_per_deg_lon
    length_km = _nice_scalebar_km(map_width_km * length_fraction)
    if length_km <= 0:
        return

    length_deg = length_km / km_per_deg_lon
    span_x = maxx - minx
    span_y = maxy - miny

    if use_axes_coords:
        max_width_axes = max(axes_x_right - axes_x_left_min, 0.12)
        width_axes = length_deg / max(span_x, 1e-12)
        if width_axes > max_width_axes:
            length_deg = max_width_axes * span_x
            length_km = float(length_deg * km_per_deg_lon)
        width_axes = length_deg / max(span_x, 1e-12)
        x_left_axes = axes_x_right - width_axes
        if x_left_axes < axes_x_left_min:
            x_left_axes = axes_x_left_min
            length_deg = (axes_x_right - x_left_axes) * span_x
            length_km = float(length_deg * km_per_deg_lon)
        y_bottom_axes = axes_y_bottom
        seg_w_axes = width_axes / float(n_segments)
        tr = ax.transAxes
        for i in range(n_segments):
            face = "#111111" if i % 2 == 0 else "#ffffff"
            rect = Rectangle(
                (x_left_axes + i * seg_w_axes, y_bottom_axes),
                seg_w_axes,
                axes_bar_height,
                transform=tr,
                facecolor=face,
                edgecolor="none",
                linewidth=0,
                clip_on=False,
                zorder=25,
            )
            ax.add_patch(rect)
        frame = Rectangle(
            (x_left_axes, y_bottom_axes),
            width_axes,
            axes_bar_height,
            transform=tr,
            fill=False,
            edgecolor="#111111",
            linewidth=1.05,
            clip_on=False,
            zorder=26,
        )
        ax.add_patch(frame)
        gap_axes = 0.008
        label_kwargs = dict(
            fontsize=7,
            fontfamily="serif",
            color="#111111",
            clip_on=False,
            transform=tr,
            zorder=27,
        )
        x_bar_right = x_left_axes + width_axes
        y_lab = y_bottom_axes + axes_bar_height + gap_axes
        ax.text(x_left_axes, y_lab, "0", ha="center", va="bottom", **label_kwargs)
        ax.text(
            x_bar_right,
            y_lab,
            f"{length_km:g}",
            ha="right",
            va="bottom",
            **label_kwargs,
        )
        km_gap_axes = 0.009
        ax.text(
            min(x_bar_right + km_gap_axes, 0.988),
            y_lab,
            "km",
            ha="left",
            va="bottom",
            fontsize=7,
            fontfamily="serif",
            style="italic",
            color="#111111",
            clip_on=False,
            transform=tr,
            zorder=27,
        )
        return

    x_data_left = minx + span_x * x0_frac
    x_data_right = x_data_left + length_deg
    y_bottom = miny + span_y * y_frac
    bar_h = span_y * bar_height_frac

    seg_w = length_deg / float(n_segments)
    for i in range(n_segments):
        face = "#111111" if i % 2 == 0 else "#ffffff"
        rect = Rectangle(
            (x_data_left + i * seg_w, y_bottom),
            seg_w,
            bar_h,
            facecolor=face,
            edgecolor="none",
            linewidth=0,
            clip_on=False,
            zorder=25,
        )
        ax.add_patch(rect)

    frame = Rectangle(
        (x_data_left, y_bottom),
        length_deg,
        bar_h,
        fill=False,
        edgecolor="#111111",
        linewidth=1.05,
        clip_on=False,
        zorder=26,
    )
    ax.add_patch(frame)

    label_kwargs = dict(
        fontsize=7,
        fontfamily="serif",
        color="#111111",
        clip_on=False,
        zorder=27,
    )
    gap = span_y * 0.006
    y_lab_data = y_bottom + bar_h + gap
    ax.text(x_data_left, y_lab_data, "0", ha="center", va="bottom", **label_kwargs)
    ax.text(
        x_data_right,
        y_lab_data,
        f"{length_km:g}",
        ha="right",
        va="bottom",
        **label_kwargs,
    )
    ax.text(
        x_data_right + max(length_deg * 0.030, span_x * 0.004),
        y_lab_data,
        "km",
        ha="left",
        va="bottom",
        fontsize=7,
        fontfamily="serif",
        style="italic",
        color="#111111",
        clip_on=False,
        zorder=27,
    )


def add_horizontal_scalebar_km(
    ax: Axes,
    *,
    palette: StudyAreaPalette,
    length_fraction: float = 0.22,
    y_frac: float = 0.06,
    x0_frac: float = 0.58,
) -> None:
    """Backward-compatible alias for the segmented scale bar."""
    add_segmented_scalebar_km(
        ax,
        palette=palette,
        length_fraction=max(length_fraction, 0.18),
        y_frac=max(y_frac * 0.45, 0.024),
        x0_frac=max(x0_frac, 0.66),
    )


def add_panel_letter_serif(ax: Axes, letter: str, *, fontsize: int = 14) -> None:
    """Bold serif panel tag in upper-left data padding (no box)."""
    ax.text(
        0.02,
        0.98,
        letter,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        fontfamily="serif",
        va="top",
        ha="left",
        color="#111111",
        zorder=30,
    )


def study_area_legend_patch(
    hatch: str = "///",
    *,
    label: str = "Study area (Cerrado-MG)",
) -> Patch:
    """Legend patch matching hatched study area styling."""
    return Patch(
        facecolor="#e8f5e9",
        edgecolor="#1b4332",
        hatch=hatch,
        linewidth=1.0,
        label=label,
    )


def study_area_solid_legend_patch(
    *,
    facecolor: str = "#e8f5e9",
    edgecolor: str = "#1b4332",
    label: str = "Study area",
) -> Patch:
    """Legend patch matching solid study-area fill."""
    return Patch(
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.8,
        label=label,
    )
