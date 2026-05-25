# src/visualization/study_area.py
"""Three-panel study-area figure styled after Yang et al. 2026 (Figure 1).

Renders:

- Panel (a). Country context: all federative units, with one state highlighted
  in a single solid colour. The reader sees where the AOI sits in the country.
- Panel (b). State zoom: the highlighted state, with the focal biome polygon
  drawn on top in green.
- Panel (c). Elevation: a clipped DEM rendered in a green-yellow-red ramp,
  with the state and biome outlines overlaid for spatial reference.

Every visual choice is concentrated in a `StudyAreaPalette` dataclass that can
be constructed from the `boundaries.palette` section of `config/config.yaml`,
so changing colours or linewidths never requires editing this file.

This module is the canonical implementation; scripts should import it rather
than reproduce the layout inline.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Optional

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class StudyAreaPalette:
    """Centralised colour and linewidth controls for the 3-panel figure.

    Defaults reproduce the look of Yang et al. 2026 Figure 1: muted greys for
    inactive context, an orange highlight for the focal state, green for the
    focal biome, and a green-yellow-red elevation ramp.
    """

    # Panel (a). Country context.
    state_inactive_facecolor: str = "#f5f5f5"
    state_inactive_edgecolor: str = "#9e9e9e"
    state_inactive_linewidth: float = 0.5
    state_highlight_facecolor: str = "#fdb863"
    state_highlight_edgecolor: str = "#252525"
    state_highlight_linewidth: float = 1.2

    # Panel (b). State zoom.
    state_neutral_facecolor: str = "#fdb863"
    state_neutral_edgecolor: str = "#252525"
    state_neutral_linewidth: float = 1.2
    biome_facecolor: str = "#2ca25f"
    biome_edgecolor: str = "#005824"
    biome_alpha: float = 0.85
    biome_linewidth: float = 1.0

    # Panel (c). Elevation.
    dem_cmap: str = "RdYlGn_r"
    dem_state_edgecolor: str = "#252525"
    dem_state_linewidth: float = 0.6
    dem_biome_edgecolor: str = "#000000"
    dem_biome_linewidth: float = 1.2

    # Frame and decoration.
    neatline_color: str = "#000000"
    neatline_linewidth: float = 0.8
    panel_label_color: str = "#000000"
    panel_label_fontsize: int = 13
    legend_facecolor: str = "#ffffff"
    legend_edgecolor: str = "#252525"
    legend_fontsize: int = 9
    tick_fontsize: int = 8
    background_color: str = "#ffffff"

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> "StudyAreaPalette":
        """Build a palette from a dict of overrides; unknown keys raise."""
        if not data:
            return cls()
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise KeyError(
                f"Unknown palette keys: {sorted(unknown)}. Known: {sorted(known)}"
            )
        return cls(**data)

    def with_overrides(self, **kwargs: Any) -> "StudyAreaPalette":
        return replace(self, **kwargs)


# Cap longest edge of the DEM read window for panel (c); masked bilinear resampling.
_STUDY_AREA_DEM_MAX_DISPLAY_PX: int = 8192


def _apply_geographic_ticks_and_frame(
    ax: Axes, palette: StudyAreaPalette, n_ticks: int
) -> None:
    ax.xaxis.set_major_locator(MaxNLocator(n_ticks))
    ax.yaxis.set_major_locator(MaxNLocator(n_ticks))
    ax.xaxis.set_major_formatter(_deg_formatter("lon"))
    ax.yaxis.set_major_formatter(_deg_formatter("lat"))
    ax.tick_params(labelsize=palette.tick_fontsize, length=2)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(palette.neatline_color)
        spine.set_linewidth(palette.neatline_linewidth)

    ax.set_facecolor(palette.background_color)


def _expand_axes_to_subplot_cell(ax: Axes) -> None:
    """Resize the axes rectangle to the full GridSpec cell (before aspect shrink).

    With ``adjustable="box"``, equal aspect shrinks the axes inside the cell by a
    data-dependent amount, so stacked panels can end up with different frame sizes.
    Left-column panels call this before fitting limits to the true cell geometry.
    """
    spec = ax.get_subplotspec()
    if spec is None:
        return
    fig = ax.figure
    fig.canvas.draw()
    cell = spec.get_position(fig)
    ax.set_position((cell.x0, cell.y0, cell.width, cell.height))


def _set_axes_geographic(
    ax: Axes,
    bounds: tuple[float, float, float, float],
    *,
    palette: StudyAreaPalette,
    pad_frac: float = 0.04,
    n_ticks: int = 4,
    fit_data_limits_to_axes_box: bool = False,
    stretch_to_axes_box: bool = False,
    show_degree_ticks: bool = True,
) -> None:
    """Apply padded geographic limits, equal aspect, ticks, and neatline."""
    if fit_data_limits_to_axes_box and not stretch_to_axes_box:
        _expand_axes_to_subplot_cell(ax)

    minx, miny, maxx, maxy = bounds
    dx0 = maxx - minx
    dy0 = maxy - miny
    pad_x = pad_frac * dx0
    pad_y = pad_frac * dy0
    cx = 0.5 * (minx + maxx)
    cy = 0.5 * (miny + maxy)
    dx = dx0 + 2 * pad_x
    dy = dy0 + 2 * pad_y

    if fit_data_limits_to_axes_box:
        fig = ax.figure
        fig.canvas.draw()
        pos = ax.get_position()
        box_ratio = pos.width / max(pos.height, 1e-9)
        data_ratio = dx / max(dy, 1e-12)
        if data_ratio > box_ratio:
            dy_fit = dx / box_ratio
            ax.set_xlim(cx - dx / 2, cx + dx / 2)
            ax.set_ylim(cy - dy_fit / 2, cy + dy_fit / 2)
        else:
            dx_fit = dy * box_ratio
            ax.set_xlim(cx - dx_fit / 2, cx + dx_fit / 2)
            ax.set_ylim(cy - dy / 2, cy + dy / 2)
    else:
        ax.set_xlim(minx - pad_x, maxx + pad_x)
        ax.set_ylim(miny - pad_y, maxy + pad_y)

    if fit_data_limits_to_axes_box and stretch_to_axes_box:
        ax.set_aspect("auto")
    else:
        ax.set_aspect("equal", adjustable="box")
    if show_degree_ticks:
        _apply_geographic_ticks_and_frame(ax, palette, n_ticks)
    else:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(palette.neatline_color)
            spine.set_linewidth(palette.neatline_linewidth)
        ax.set_facecolor(palette.background_color)


def _deg_formatter(degree_axis: str) -> FuncFormatter:
    """Tick formatter that emits `28°S`, `45°W`, etc."""

    def fmt(x: float, _pos: int) -> str:
        if degree_axis == "lon":
            hemi = "E" if x >= 0 else "W"
        else:
            hemi = "N" if x >= 0 else "S"
        return f"{abs(x):.0f}°{hemi}"

    return FuncFormatter(fmt)


def _add_panel_label(ax: Axes, label: str, palette: StudyAreaPalette) -> None:
    """Bold serif panel tag (same style as Phase 1a EDA maps)."""
    ax.text(
        0.02,
        0.98,
        label,
        transform=ax.transAxes,
        fontsize=palette.panel_label_fontsize,
        fontweight="bold",
        fontfamily="serif",
        color=palette.panel_label_color,
        verticalalignment="top",
        horizontalalignment="left",
        zorder=30,
    )


def _eda_segmented_scalebar(ax: Axes, palette: StudyAreaPalette) -> None:
    from src.visualization.eda_cartography import add_segmented_scalebar_km

    add_segmented_scalebar_km(ax, palette=palette)


def _panel_country_with_state_highlight(
    ax: Axes,
    *,
    states: gpd.GeoDataFrame,
    state_code: str,
    palette: StudyAreaPalette,
    state_label: str,
) -> None:
    code_col = _resolve_state_code_column(states)
    inactive = states[states[code_col].astype(str).str.upper() != state_code.upper()]
    highlight = states[states[code_col].astype(str).str.upper() == state_code.upper()]
    if highlight.empty:
        raise ValueError(
            f"State code {state_code} not found in column '{code_col}'. "
            f"Available: {sorted(states[code_col].astype(str).unique())[:8]} ..."
        )

    inactive.plot(
        ax=ax,
        facecolor=palette.state_inactive_facecolor,
        edgecolor=palette.state_inactive_edgecolor,
        linewidth=palette.state_inactive_linewidth,
    )
    highlight.plot(
        ax=ax,
        facecolor=palette.state_highlight_facecolor,
        edgecolor=palette.state_highlight_edgecolor,
        linewidth=palette.state_highlight_linewidth,
    )

    _set_axes_geographic(
        ax,
        bounds=tuple(states.total_bounds),
        palette=palette,
        fit_data_limits_to_axes_box=True,
    )
    _add_panel_label(ax, "(a)", palette)
    _eda_segmented_scalebar(ax, palette)

    handles = [
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor=palette.state_highlight_facecolor,
            edgecolor=palette.state_highlight_edgecolor,
        ),
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor=palette.state_inactive_facecolor,
            edgecolor=palette.state_inactive_edgecolor,
        ),
    ]
    ax.legend(
        handles,
        [state_label, "Other federative units"],
        loc="lower left",
        fontsize=palette.legend_fontsize,
        frameon=True,
        facecolor=palette.legend_facecolor,
        edgecolor=palette.legend_edgecolor,
    )


def _panel_state_with_biome(
    ax: Axes,
    *,
    state: gpd.GeoDataFrame,
    biome_mask: gpd.GeoDataFrame,
    palette: StudyAreaPalette,
    state_label: str,
    biome_label: str,
) -> None:
    state.plot(
        ax=ax,
        facecolor=palette.state_neutral_facecolor,
        edgecolor=palette.state_neutral_edgecolor,
        linewidth=palette.state_neutral_linewidth,
    )
    biome_mask.plot(
        ax=ax,
        facecolor=palette.biome_facecolor,
        edgecolor=palette.biome_edgecolor,
        linewidth=palette.biome_linewidth,
        alpha=palette.biome_alpha,
    )

    _set_axes_geographic(
        ax,
        bounds=tuple(state.total_bounds),
        palette=palette,
        fit_data_limits_to_axes_box=True,
    )
    _add_panel_label(ax, "(b)", palette)
    _eda_segmented_scalebar(ax, palette)

    handles = [
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor=palette.state_neutral_facecolor,
            edgecolor=palette.state_neutral_edgecolor,
        ),
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor=palette.biome_facecolor,
            edgecolor=palette.biome_edgecolor,
            alpha=palette.biome_alpha,
        ),
    ]
    ax.legend(
        handles,
        [state_label, biome_label],
        loc="lower left",
        fontsize=palette.legend_fontsize,
        frameon=True,
        facecolor=palette.legend_facecolor,
        edgecolor=palette.legend_edgecolor,
    )


def _read_dem_window_masked(
    dem_path: Path,
    *,
    window_bounds_projected: tuple[float, float, float, float],
    max_display_pixels: int,
) -> tuple[np.ma.MaskedArray, tuple[float, float, float, float]]:
    """Read a DEM subset aligned to CRS axis-aligned bounds; returns masked array and extent.

    ``window_bounds_projected`` is ``(minx, miny, maxx, maxy)`` in the DEM CRS.
    Returned extent order is ``(left, right, bottom, top)`` for matplotlib ``imshow``.
    """
    import rasterio
    from rasterio.enums import Resampling as RioResampling
    from rasterio.windows import Window, bounds as window_bounds, from_bounds

    minx, miny, maxx, maxy = window_bounds_projected
    with rasterio.open(dem_path) as src:
        if src.crs is None:
            raise RuntimeError(f"DEM at {dem_path} has no CRS; cannot read window.")
        full_win = Window(0, 0, src.width, src.height)
        win = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
        win = win.intersection(full_win).round_lengths().round_offsets()
        if win.width < 1 or win.height < 1:
            win = full_win
        scale = min(
            max_display_pixels / win.height,
            max_display_pixels / win.width,
            1.0,
        )
        out_h = max(1, int(round(win.height * scale)))
        out_w = max(1, int(round(win.width * scale)))
        arr = src.read(
            1,
            window=win,
            out_shape=(out_h, out_w),
            masked=True,
            resampling=RioResampling.bilinear,
        )
        left, bottom, right, top = window_bounds(win, src.transform)
    extent = (float(left), float(right), float(bottom), float(top))
    return np.ma.asarray(arr, dtype=np.float64), extent


def _panel_state_with_elevation(
    ax: Axes,
    *,
    state: gpd.GeoDataFrame,
    biome_mask: gpd.GeoDataFrame,
    dem_path: Path,
    palette: StudyAreaPalette,
    state_label: str,
    biome_label: str,
    max_display_pixels: int = _STUDY_AREA_DEM_MAX_DISPLAY_PX,
    dem_window_pad_frac: float = 0.06,
) -> None:
    import rasterio

    from src.visualization.eda_cartography import (
        add_compass_rose,
        add_segmented_scalebar_km,
    )

    with rasterio.open(dem_path) as _src_probe:
        dem_crs = _src_probe.crs
        if dem_crs is None:
            raise RuntimeError(f"DEM at {dem_path} has no CRS.")
    state_dem_crs = state.to_crs(dem_crs)
    biome_dem_crs = biome_mask.to_crs(dem_crs)

    bminx, bminy, bmaxx, bmaxy = biome_dem_crs.total_bounds
    pad_x = dem_window_pad_frac * (bmaxx - bminx)
    pad_y = dem_window_pad_frac * (bmaxy - bminy)
    read_bounds = (
        bminx - pad_x,
        bminy - pad_y,
        bmaxx + pad_x,
        bmaxy + pad_y,
    )

    plot_raster, extent = _read_dem_window_masked(
        dem_path,
        window_bounds_projected=read_bounds,
        max_display_pixels=max_display_pixels,
    )

    finite = plot_raster.compressed()
    if finite.size == 0:
        raise RuntimeError(
            f"DEM at {dem_path} contains no finite values in AOI window."
        )
    vmin = float(np.percentile(finite, 1))
    vmax = float(np.percentile(finite, 99))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmin = float(np.nanmin(finite))
        vmax = float(np.nanmax(finite))
        if vmax <= vmin:
            vmax = vmin + 1.0

    cmap = plt.get_cmap(palette.dem_cmap).copy()
    cmap.set_bad(color=palette.background_color, alpha=0.0)
    norm = Normalize(vmin=vmin, vmax=vmax, clip=False)
    img = ax.imshow(
        plot_raster,
        cmap=cmap,
        norm=norm,
        extent=extent,
        origin="upper",
        interpolation="nearest",
        zorder=1,
        rasterized=True,
    )

    state_dem_crs.boundary.plot(
        ax=ax,
        edgecolor=palette.dem_state_edgecolor,
        linewidth=palette.dem_state_linewidth,
        zorder=5,
    )
    biome_dem_crs.boundary.plot(
        ax=ax,
        edgecolor=palette.dem_biome_edgecolor,
        linewidth=palette.dem_biome_linewidth,
        zorder=5,
    )

    _set_axes_geographic(
        ax,
        bounds=tuple(biome_dem_crs.total_bounds),
        palette=palette,
        pad_frac=0.055,
        fit_data_limits_to_axes_box=True,
        stretch_to_axes_box=True,
    )
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", labelright=True, labelleft=False, pad=2)
    _add_panel_label(ax, "(c)", palette)
    add_compass_rose(ax, cx=0.90, cy=0.88, zoom=0.145)

    cax = ax.inset_axes([0.022, 0.063, 0.46, 0.028])
    cbar = ax.figure.colorbar(img, cax=cax, orientation="horizontal")
    cbar.set_label(
        "Elevation (m)",
        fontsize=palette.legend_fontsize,
        labelpad=3,
    )
    cbar.ax.tick_params(labelsize=max(palette.tick_fontsize - 1, 7))
    cbar.update_normal(img)

    add_segmented_scalebar_km(
        ax,
        palette=palette,
        use_axes_coords=True,
        axes_y_bottom=0.063,
        axes_x_right=0.962,
        axes_bar_height=0.012,
        axes_x_left_min=0.50,
        length_fraction=0.22,
    )

    handles = [
        Line2D(
            [0], [0], color=palette.dem_state_edgecolor, lw=palette.dem_state_linewidth
        ),
        Line2D(
            [0], [0], color=palette.dem_biome_edgecolor, lw=palette.dem_biome_linewidth
        ),
    ]
    leg = ax.legend(
        handles,
        [state_label, biome_label],
        loc="lower left",
        bbox_to_anchor=(0.02, 0.130),
        fontsize=palette.legend_fontsize,
        frameon=True,
        facecolor=palette.legend_facecolor,
        edgecolor=palette.legend_edgecolor,
    )
    leg.set_zorder(40)


def _resolve_state_code_column(states: gpd.GeoDataFrame) -> str:
    """Pick the column geobr exposes for the two-letter UF code.

    geobr's `read_state` typically uses `abbrev_state` for the two-letter code
    and `code_state` for the IBGE numeric code. We accept either alphabetic
    column and fall back to a small set of common alternatives.
    """
    for candidate in ("abbrev_state", "sigla", "uf"):
        if candidate in states.columns:
            return candidate
    raise KeyError(
        f"Could not find a state-code column in geobr output. "
        f"Columns present: {list(states.columns)}"
    )


def plot_study_area(
    *,
    states: gpd.GeoDataFrame,
    state_focus: gpd.GeoDataFrame,
    biome_mask: gpd.GeoDataFrame,
    dem_path: Path,
    state_code: str,
    state_label: str,
    biome_label: str,
    target_crs: str = "EPSG:4674",
    palette: Optional[StudyAreaPalette] = None,
    figsize: tuple[float, float] = (13.8, 9.6),
    suptitle: Optional[str] = None,
) -> tuple[Figure, dict[str, Axes]]:
    """Render the 3-panel study-area figure.

    Inputs
    ------
    states         : GeoDataFrame of all country-level federative units.
    state_focus    : GeoDataFrame containing only the highlighted state.
    biome_mask     : GeoDataFrame of the biome-within-state intersection.
    dem_path       : Path to a GeoTIFF DEM clipped to (or covering) `biome_mask`.
    state_code     : Two-letter UF code (e.g. "MG") used to highlight in panel (a).
    state_label    : Human-readable state name shown in legends.
    biome_label    : Human-readable biome name shown in legends.
    target_crs     : Common CRS for the vector layers (default EPSG:4674).
    palette        : Optional StudyAreaPalette; default = paper-style defaults.
    figsize        : Figure size in inches.
    suptitle       : Optional figure-wide title.

    Returns the figure and a dict of named Axes (`a`, `b`, `c`).
    """
    from src.visualization.eda_cartography import eda_serif_rcparams

    plt.rcParams.update(eda_serif_rcparams())

    pal = palette or StudyAreaPalette()

    states = states.to_crs(target_crs)
    state_focus = state_focus.to_crs(target_crs)
    biome_mask = biome_mask.to_crs(target_crs)

    fig = plt.figure(figsize=figsize, facecolor=pal.background_color)
    # Outer 1x2: the left column is sized so each stacked panel is close to a
    # square axes box, while panel (c) keeps the full-height wide frame.
    outer = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[0.78, 1.52],
        wspace=0.010,
        left=0.058,
        right=0.962,
        top=0.962,
        bottom=0.058,
    )
    left_stack = outer[0, 0].subgridspec(nrows=2, ncols=1, hspace=0.045)
    ax_a = fig.add_subplot(left_stack[0, 0])
    ax_b = fig.add_subplot(left_stack[1, 0])
    ax_c = fig.add_subplot(outer[0, 1])

    _panel_country_with_state_highlight(
        ax_a,
        states=states,
        state_code=state_code,
        palette=pal,
        state_label=state_label,
    )
    _panel_state_with_biome(
        ax_b,
        state=state_focus,
        biome_mask=biome_mask,
        palette=pal,
        state_label=state_label,
        biome_label=biome_label,
    )
    _panel_state_with_elevation(
        ax_c,
        state=state_focus,
        biome_mask=biome_mask,
        dem_path=dem_path,
        palette=pal,
        state_label=state_label,
        biome_label=biome_label,
    )

    if suptitle:
        fig.suptitle(suptitle, fontsize=14, y=0.995)

    return fig, {"a": ax_a, "b": ax_b, "c": ax_c}


def save_figure(fig: Figure, path: Path, *, dpi: int = 300) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.035)
    return path


def render_from_config(config_path: Path, output_path: Path, *, dpi: int = 300) -> Path:
    """Load cached study-area inputs and render the canonical figure."""
    from src.data.fetch_boundaries import BoundariesConfig, project_root

    root = project_root()
    cfg = BoundariesConfig.from_yaml(config_path, root)
    missing = [
        path
        for path in (cfg.output_geojson, cfg.output_states_geojson, cfg.output_dem)
        if not path.exists()
    ]
    if missing:
        missing_txt = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Missing study-area input(s): {missing_txt}. "
            "Run `make fetch-boundaries fetch-elevation` first."
        )

    states = gpd.read_file(cfg.output_states_geojson)
    code_col = _resolve_state_code_column(states)
    state_focus = states[
        states[code_col].astype(str).str.upper() == cfg.state_code.upper()
    ].copy()
    if state_focus.empty:
        raise ValueError(
            f"State code {cfg.state_code} not found in cached state file "
            f"{cfg.output_states_geojson}."
        )
    biome_mask = gpd.read_file(cfg.output_geojson)
    palette = StudyAreaPalette.from_dict(cfg.palette)
    fig, _axes = plot_study_area(
        states=states,
        state_focus=state_focus,
        biome_mask=biome_mask,
        dem_path=cfg.output_dem,
        state_code=cfg.state_code,
        state_label=f"Minas Gerais ({cfg.state_code})",
        biome_label=f"{cfg.biome_name} within MG",
        target_crs=cfg.target_crs,
        palette=palette,
        suptitle=None,
    )
    return save_figure(fig, output_path, dpi=dpi)


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render the Cerrado-MG study-area figure."
    )
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/figures/cerrado_mg_study_area.png"),
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        out = render_from_config(args.config, args.output, dpi=args.dpi)
    except Exception:
        logger.exception("Study-area figure render failed")
        return 1
    logger.info("Wrote %s", out)
    plt.close("all")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
