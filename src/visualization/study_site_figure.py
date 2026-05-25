# src/visualization/study_site_figure.py
"""Study-area figure: Cerrado-MG footprint with evaluation conservation units and buffer zones.

Layout (``figures.study_site`` in ``config/config.yaml``):

- **Single row** of ``1 + len(zoom_panel_order)`` axes (panel **(a)** overview plus **(b)+**
  zoom maps). Drop any AOI from ``zoom_panel_order`` (and matching ``aoi_labels`` /
  ``pin_offsets_points`` keys) to remove it from the figure without touching pipeline code.

- Panel **(a)**, ``overview_mode: cerrado_only`` (default): MapBiomas-style mint fill and
  bold outline for **Cerrado-within-MG only** (no full Minas Gerais backdrop). Coloured
  conservation-unit hulls, pins, and legend. English legend strings use **conservation
  unit** (Brazilian statutory UC under SNUC) and **buffer zone** for zona de
  amortecimento.

- Zoom panels: conservation-unit boundary (solid) and buffer zone when IDE-Sisema
  provides geometry (tint + dashed outer boundary). Fire dots are optional
  (``show_fires``).

Legacy ``overview_mode: mg_state_cerrado`` keeps the older state-plus-biome backdrop.

Canonical CLI: ``python -m src.visualization.study_site_figure`` or ``make study-site-figure``.
Elevation DEM facets (**wide overview (a) on top**, then **one row per AOI** as **vector | DEM**;
YAML ``individual_exports`` also writes separate PNGs). ``make study-site-elevation-facets-figure`` or ``--variant elevation_facets``.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
from shapely.geometry import LineString, MultiLineString, mapping
from shapely.geometry.base import BaseGeometry

from src.config.sampling import project_root, resolve_path
from src.data.aoi_loader import (
    CNUC_DEFAULT_SHP,
    aoi_specs_from_yaml,
    load_aoi_layers,
)
from src.data.fetch_boundaries import BoundariesConfig
from src.visualization.eda_cartography import (
    add_compass_rose,
    add_minimal_north_arrow,
    add_segmented_scalebar_km,
    draw_admin_outline,
    draw_solid_study_area,
    eda_serif_rcparams,
)
from src.visualization.multi_panel_geo import (
    fires_geodataframe_from_parquet,
    pad_xy_bounds,
    pad_xy_bounds_xy,
    qualitative_colors,
)
from src.visualization.study_area import (
    StudyAreaPalette,
    _deg_formatter,
    _read_dem_window_masked,
    _set_axes_geographic,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

# English legend wording (Brazilian UC under SNUC; buffer zone for ZA).
LBL_STUDY_EXTENT = "Cerrado in MG"
LBL_CU_BOUNDARY = "CU boundary"
LBL_BUFFER_ZONE = "Buffer zone"
LBL_LEGEND_TITLE_CUS = "Conservation units"

_DEM_ZOOM_MAX_PX = 6144
_DEFAULT_DEM_EXPORT_MAX_PX = 10240

_DEFAULT_PIN_OFFSETS_POINTS = (
    (14, 14),
    (-52, 18),
    (18, -28),
    (-56, -18),
)


def _deg_min_formatter(degree_axis: str) -> FuncFormatter:
    """Formatter for small AOI extents where whole-degree labels collapse."""

    def fmt(x: float, _pos: int) -> str:
        if degree_axis == "lon":
            hemi = "E" if x >= 0 else "W"
        else:
            hemi = "N" if x >= 0 else "S"
        val = abs(float(x))
        deg = int(np.floor(val))
        minutes = int(round((val - deg) * 60.0))
        if minutes == 60:
            deg += 1
            minutes = 0
        return f"{deg}°{minutes:02d}'{hemi}"

    return FuncFormatter(fmt)


def _empty_point_geodataframe(crs: Any) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=crs))


def _state_focus_from_cached_states(
    states: gpd.GeoDataFrame, state_code: str
) -> gpd.GeoDataFrame:
    """Return one state from the cached geobr states file without network calls."""
    candidates = (
        "abbrev_state",
        "sigla_uf",
        "SIGLA_UF",
        "code_state",
        "CD_UF",
        "uf",
    )
    code_col = next((col for col in candidates if col in states.columns), None)
    if code_col is None:
        raise KeyError(
            "Could not find a state-code column in cached states. "
            f"Available columns: {list(states.columns)}"
        )
    focus = states[
        states[code_col].astype(str).str.upper() == state_code.upper()
    ].copy()
    if focus.empty:
        raise ValueError(
            f"State code {state_code} not found in cached states column {code_col}."
        )
    return focus


@dataclass(frozen=True)
class StudySiteFigureSettings:
    """Declarative knobs for study-site figures (``overview_height_ratio`` sizes row **(a)** in elevation facets)."""

    layout: str
    overview_mode: str
    show_fires: bool
    overview_width_ratio: float
    cerrado_fill_facecolor: str
    cerrado_outline_linewidth: float
    output_path: Path
    positives_path: Optional[Path]
    pin_offsets_points: dict[str, tuple[float, float]]
    zoom_pad_frac: float
    overview_fire_size: float
    overview_fire_alpha: float
    zoom_fire_size: float
    zoom_fire_alpha: float
    zoom_panel_order: tuple[str, ...]
    aoi_labels: dict[str, str]
    figsize: tuple[float, float]
    zoom_scale_axes_x_right: float
    zoom_scale_axes_x_left_min: float
    overview_height_ratio: float


@dataclass(frozen=True)
class StudySiteIndividualExportSettings:
    """Per-file PNG exports under ``output_dir`` (overview plus ``zoom_subdir`` AOI maps)."""

    output_dir: Path
    write_composite: bool
    dpi_overview: int
    dpi_zoom_vector: int
    dpi_zoom_dem: int
    overview_figsize: tuple[float, float]
    zoom_vector_figsize: tuple[float, float]
    zoom_dem_figsize: tuple[float, float]
    dem_max_pixels: int
    overview_basename: str
    zoom_subdir: str


# Buffer-zone hull on locator DEM panels (high-contrast blue dashed line).
_LOCATOR_BUFFER_ZONE_COLOR = "#1d6cb5"


@dataclass(frozen=True)
class _AOILocatorPanelLayout:
    """Asymmetric map frames: compact Cerrado overview, wide DEM zoom."""

    left_map: tuple[float, float, float, float]
    right_map: tuple[float, float, float, float]
    left_lon: tuple[float, float, float, float]
    right_cbar: tuple[float, float, float, float]


@dataclass(frozen=True)
class StudySiteAOILocatorSettings:
    """Per-AOI locator maps: Cerrado-MG overview plus live DEM zoom panel."""

    output_dir: Path
    zoom_panel_order: tuple[str, ...]
    aoi_labels: dict[str, str]
    figsize: tuple[float, float]
    panel_map_width_frac: float
    zoom_pad_frac: float
    dem_max_pixels: int
    buffer_zone_line_color: str
    cerrado_fill_facecolor: str
    cerrado_outline_linewidth: float


def study_site_individual_exports_from_yaml(
    payload: dict[str, Any], root: Path
) -> Optional[StudySiteIndividualExportSettings]:
    """Parse ``figures.study_site_elevation_facets.individual_exports``; omitted block returns None."""
    raw = ((payload.get("figures") or {}).get("study_site_elevation_facets") or {}).get(
        "individual_exports"
    ) or {}
    if not raw:
        return None
    out_dir_val = raw.get("output_dir")
    if not out_dir_val:
        return None

    def _sz(key: str, default: tuple[float, float]) -> tuple[float, float]:
        v = raw.get(key)
        if v is None:
            v = list(default)
        if len(v) != 2:
            raise ValueError(f"individual_exports.{key} must be [w, h] inches.")
        return (float(v[0]), float(v[1]))

    return StudySiteIndividualExportSettings(
        output_dir=resolve_path(root, str(out_dir_val)),
        write_composite=bool(raw.get("write_composite", True)),
        dpi_overview=int(raw.get("dpi_overview", 300)),
        dpi_zoom_vector=int(raw.get("dpi_zoom_vector", 420)),
        dpi_zoom_dem=int(raw.get("dpi_zoom_dem", 420)),
        overview_figsize=_sz("overview_figsize", (12.2, 8.6)),
        zoom_vector_figsize=_sz("zoom_vector_figsize", (6.6, 6.3)),
        zoom_dem_figsize=_sz("zoom_dem_figsize", (6.9, 6.3)),
        dem_max_pixels=int(raw.get("dem_max_pixels", _DEFAULT_DEM_EXPORT_MAX_PX)),
        overview_basename=str(
            raw.get("overview_basename", "overview_cerrado_mg_aois.png")
        ),
        zoom_subdir=str(raw.get("zoom_subdir", "zoom")),
    )


def study_site_aoi_locator_settings_from_yaml(
    payload: dict[str, Any], root: Path
) -> StudySiteAOILocatorSettings:
    """Parse ``figures.study_site_aoi_locators`` with AOI order inherited when omitted."""
    figures = payload.get("figures") or {}
    raw = figures.get("study_site_aoi_locators") or {}
    paths_block = payload.get("paths") or {}
    reports_dir = resolve_path(root, paths_block.get("reports", "reports"))
    default_output_dir = reports_dir / "figures" / "study_site_pf_sc" / "aoi_locators"

    order_raw = raw.get("zoom_panel_order")
    if order_raw is None:
        order_raw = (figures.get("study_site_elevation_facets") or {}).get(
            "zoom_panel_order"
        )
    if order_raw is None:
        order_raw = (figures.get("study_site") or {}).get("zoom_panel_order")
    if order_raw is None:
        order_raw = [
            str(entry["id"])
            for entry in (payload.get("aois") or {}).get("cnuc_codes", [])
        ]
    if not order_raw or not isinstance(order_raw, (list, tuple)):
        raise KeyError(
            "figures.study_site_aoi_locators.zoom_panel_order must be a non-empty list "
            "or must be inferable from the study-site config."
        )
    zoom_order = tuple(str(x) for x in order_raw)

    labels: dict[str, str] = {}
    labels.update(
        {
            str(k): str(v)
            for k, v in (
                (figures.get("study_site") or {}).get("aoi_labels") or {}
            ).items()
        }
    )
    labels.update(
        {
            str(k): str(v)
            for k, v in (
                (figures.get("study_site_elevation_facets") or {}).get("aoi_labels")
                or {}
            ).items()
        }
    )
    labels.update({str(k): str(v) for k, v in (raw.get("aoi_labels") or {}).items()})

    missing = [aoi_id for aoi_id in zoom_order if aoi_id not in labels]
    if missing:
        config_names = {
            str(entry["id"]): str(entry.get("name", entry["id"]))
            for entry in (payload.get("aois") or {}).get("cnuc_codes", [])
        }
        labels.update({aoi_id: config_names.get(aoi_id, aoi_id) for aoi_id in missing})

    figsize = raw.get("figsize") or [14.2, 9.4]
    if len(figsize) != 2:
        raise ValueError("figures.study_site_aoi_locators.figsize must be [w, h].")

    ind = study_site_individual_exports_from_yaml(payload, root)
    default_dem_max_px = ind.dem_max_pixels if ind is not None else _DEFAULT_DEM_EXPORT_MAX_PX

    site_raw = figures.get("study_site") or {}

    return StudySiteAOILocatorSettings(
        output_dir=resolve_path(root, raw.get("output_dir", str(default_output_dir))),
        zoom_panel_order=zoom_order,
        aoi_labels={aoi_id: labels[aoi_id] for aoi_id in zoom_order},
        figsize=(float(figsize[0]), float(figsize[1])),
        panel_map_width_frac=float(
            raw.get(
                "panel_map_width_frac",
                raw.get("right_map_width_frac", raw.get("left_map_width_frac", 0.43)),
            )
        ),
        zoom_pad_frac=float(raw.get("zoom_pad_frac", 0.10)),
        dem_max_pixels=int(raw.get("dem_max_pixels", default_dem_max_px)),
        buffer_zone_line_color=str(
            raw.get("buffer_zone_line_color", _LOCATOR_BUFFER_ZONE_COLOR)
        ),
        cerrado_fill_facecolor=str(
            raw.get(
                "cerrado_fill_facecolor",
                site_raw.get("cerrado_fill_facecolor", "#e8f5e9"),
            )
        ),
        cerrado_outline_linewidth=float(
            raw.get(
                "cerrado_outline_linewidth",
                site_raw.get("cerrado_outline_linewidth", 1.15),
            )
        ),
    )


def _masked_dem_inside_footprint(
    plot_raster: np.ma.MaskedArray,
    extent: tuple[float, float, float, float],
    footprint_geom_dem_crs: BaseGeometry,
) -> np.ma.MaskedArray:
    """Keep elevations only inside the UC ∪ ZA polygon (pixels outside are masked)."""
    from rasterio import features
    from rasterio.transform import from_bounds

    left, right, bottom, top = extent
    arr = np.ma.asarray(plot_raster, dtype=np.float64)
    h, w = arr.shape
    transform = from_bounds(left, bottom, right, top, w, h)
    outside = features.geometry_mask(
        [mapping(footprint_geom_dem_crs)],
        out_shape=(h, w),
        transform=transform,
        invert=False,
        all_touched=True,
    )
    nodata = np.ma.getmaskarray(arr)
    return np.ma.masked_array(np.asarray(arr), mask=outside | nodata)


def _annotation_anchor_xy(geom: BaseGeometry) -> tuple[float, float]:
    """Point on the UC hull for leader lines (visible polygon, no centroid marker)."""
    bound = geom.boundary
    if bound.is_empty:
        p = geom.representative_point()
        return float(p.x), float(p.y)
    if isinstance(bound, LineString):
        pt = bound.interpolate(0.5, normalized=True)
        return float(pt.x), float(pt.y)
    if isinstance(bound, MultiLineString):
        longest = max(bound.geoms, key=lambda g: g.length)
        pt = longest.interpolate(0.5, normalized=True)
        return float(pt.x), float(pt.y)
    p = geom.representative_point()
    return float(p.x), float(p.y)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML must be a mapping: {path}")
    return data


def study_site_settings_from_yaml(
    payload: dict[str, Any], root: Path
) -> StudySiteFigureSettings:
    raw = ((payload.get("figures") or {}).get("study_site")) or {}
    if not raw:
        raise KeyError(
            "Missing figures.study_site block in config. "
            "Add figures.study_site with zoom_panel_order and aoi_labels."
        )

    paths_block = payload.get("paths") or {}
    reports_dir = resolve_path(root, paths_block.get("reports", "reports"))
    default_out = reports_dir / "figures" / "cerrado_mg_study_site_ucs.png"

    layout = str(raw.get("layout", "single_row")).strip().lower()
    if layout != "single_row":
        raise ValueError(
            f"figures.study_site.layout={layout!r} is not supported. Use layout: single_row."
        )

    overview_mode = str(raw.get("overview_mode", "cerrado_only")).strip().lower()
    if overview_mode not in {"cerrado_only", "mg_state_cerrado"}:
        raise ValueError(
            "figures.study_site.overview_mode must be cerrado_only or mg_state_cerrado."
        )

    show_fires = bool(raw.get("show_fires", False))

    phase1 = payload.get("phase1") or {}
    interim_dir = resolve_path(root, phase1.get("intermediate_dir", "data/interim"))
    step_outputs = phase1.get("step_outputs") or {}
    step1_rel = step_outputs.get("step1", "positives_step1_cerrado_mg.parquet")
    default_fire_parquet = interim_dir / Path(step1_rel)

    out_val = raw.get("output_path", str(default_out))

    positives_path: Optional[Path] = None
    if show_fires:
        fires_val = raw.get("fires_parquet_path")
        if fires_val is None:
            fires_val = raw.get("positives_path")
        if fires_val is None:
            fires_val = str(default_fire_parquet)
        positives_path = resolve_path(root, fires_val)

    offsets_raw = raw.get("pin_offsets_points") or {}
    pin_offsets: dict[str, tuple[float, float]] = {}
    if offsets_raw:
        if not isinstance(offsets_raw, dict):
            raise TypeError(
                "figures.study_site.pin_offsets_points must be a mapping of aoi_id to [dx, dy]."
            )
        for key, val in offsets_raw.items():
            if not isinstance(val, (list, tuple)) or len(val) != 2:
                raise TypeError(
                    f"pin_offsets_points[{key!r}] must be a pair [dx, dy] in points; got {val!r}."
                )
            pin_offsets[str(key)] = (float(val[0]), float(val[1]))

    order = raw.get("zoom_panel_order")
    if not order or not isinstance(order, (list, tuple)):
        raise KeyError(
            "figures.study_site.zoom_panel_order must be a non-empty list of aoi ids."
        )
    zoom_order = tuple(str(x) for x in order)

    labels_raw = raw.get("aoi_labels") or {}
    if not isinstance(labels_raw, dict):
        raise TypeError(
            "figures.study_site.aoi_labels must be a mapping of aoi_id to short label."
        )
    aoi_labels = {str(k): str(v) for k, v in labels_raw.items()}

    missing_ids = set(zoom_order) - set(aoi_labels.keys())
    if missing_ids:
        raise KeyError(
            f"figures.study_site.aoi_labels missing keys for zoom_panel_order: {sorted(missing_ids)}"
        )

    figsize = raw.get("figsize") or [21.0, 5.85]
    if len(figsize) != 2:
        raise ValueError("figures.study_site.figsize must be [width, height] inches.")

    return StudySiteFigureSettings(
        layout=layout,
        overview_mode=overview_mode,
        show_fires=show_fires,
        overview_width_ratio=float(raw.get("overview_width_ratio", 1.35)),
        cerrado_fill_facecolor=str(raw.get("cerrado_fill_facecolor", "#e8f5e9")),
        cerrado_outline_linewidth=float(raw.get("cerrado_outline_linewidth", 1.15)),
        output_path=resolve_path(root, out_val),
        positives_path=positives_path,
        pin_offsets_points=pin_offsets,
        zoom_pad_frac=float(raw.get("zoom_pad_frac", 0.22)),
        overview_fire_size=float(raw.get("overview_fire_size", 3.0)),
        overview_fire_alpha=float(raw.get("overview_fire_alpha", 0.14)),
        zoom_fire_size=float(raw.get("zoom_fire_size", 7.0)),
        zoom_fire_alpha=float(raw.get("zoom_fire_alpha", 0.55)),
        zoom_panel_order=zoom_order,
        aoi_labels=aoi_labels,
        figsize=(float(figsize[0]), float(figsize[1])),
        zoom_scale_axes_x_right=float(raw.get("zoom_scale_axes_x_right", 0.92)),
        zoom_scale_axes_x_left_min=float(raw.get("zoom_scale_axes_x_left_min", 0.42)),
        overview_height_ratio=float(raw.get("overview_height_ratio", 2.35)),
    )


def study_site_elevation_facets_merged_settings(
    payload: dict[str, Any], root: Path
) -> StudySiteFigureSettings:
    """Merge ``figures.study_site`` with ``figures.study_site_elevation_facets`` (override wins)."""
    pl = copy.deepcopy(payload)
    figsec = pl.setdefault("figures", {})
    base = dict(figsec.get("study_site") or {})
    ovr = figsec.get("study_site_elevation_facets")
    if not ovr:
        raise KeyError(
            "Missing figures.study_site_elevation_facets for the elevation-facets export."
        )
    figsec["study_site"] = {**base, **dict(ovr)}
    return study_site_settings_from_yaml(pl, root)


def _panel_overview_cerrado_only_uc_pins(
    ax: Axes,
    *,
    biome_mask: gpd.GeoDataFrame,
    fires_biome: gpd.GeoDataFrame,
    uc_layer: gpd.GeoDataFrame,
    zoom_order: tuple[str, ...],
    colors_by_id: dict[str, str],
    labels_by_id: dict[str, str],
    palette: StudyAreaPalette,
    settings: StudySiteFigureSettings,
    draw_panel_label: bool = True,
) -> None:
    """Cerrado-within-MG footprint only (EDA Map 3 style), UC outlines and leader lines."""
    target_crs = biome_mask.crs
    biome_mask = biome_mask.to_crs(target_crs)
    uc_layer = uc_layer.to_crs(target_crs)

    bounds = pad_xy_bounds(tuple(biome_mask.total_bounds), 0.015)

    draw_solid_study_area(
        ax,
        biome_mask,
        facecolor=settings.cerrado_fill_facecolor,
        edgecolor="none",
        linewidth=0.0,
        zorder=2,
    )
    draw_admin_outline(
        ax,
        biome_mask,
        edgecolor="#111111",
        linewidth=settings.cerrado_outline_linewidth,
        zorder=14,
    )

    if settings.show_fires and not fires_biome.empty:
        fires_biome.plot(
            ax=ax,
            markersize=settings.overview_fire_size,
            color="#4d4d4d",
            alpha=settings.overview_fire_alpha,
            linewidth=0,
            zorder=3,
        )

    pin_handles: list[Line2D] = [
        Line2D(
            [0],
            [0],
            color="#111111",
            lw=settings.cerrado_outline_linewidth,
            label=LBL_STUDY_EXTENT,
        ),
    ]
    for rank, aoi_id in enumerate(zoom_order):
        row = uc_layer[uc_layer["aoi_id"] == aoi_id]
        if row.empty:
            raise KeyError(f"AOI id {aoi_id!r} not found in uc_layer.")
        geom = row.geometry.iloc[0]
        color = colors_by_id[aoi_id]
        gpd.GeoSeries([geom], crs=target_crs).boundary.plot(
            ax=ax,
            color=color,
            linewidth=2.2,
            zorder=5,
        )
        ax_xy = _annotation_anchor_xy(geom)
        offs = settings.pin_offsets_points.get(aoi_id)
        if offs is None:
            dx, dy = _DEFAULT_PIN_OFFSETS_POINTS[
                rank % len(_DEFAULT_PIN_OFFSETS_POINTS)
            ]
        else:
            dx, dy = offs
        ax.annotate(
            labels_by_id[aoi_id],
            xy=ax_xy,
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=palette.legend_fontsize,
            fontfamily="serif",
            color="#111111",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#ffffff",
                edgecolor=color,
                linewidth=0.9,
                alpha=0.92,
            ),
            arrowprops=dict(arrowstyle="-", color=color, lw=1.0, shrinkA=0, shrinkB=2),
            zorder=12,
        )
        pin_handles.append(
            Line2D(
                [0], [0], color=color, lw=2.5, linestyle="-", label=labels_by_id[aoi_id]
            ),
        )

    _set_axes_geographic(
        ax,
        bounds=bounds,
        palette=palette,
        pad_frac=0.0,
        fit_data_limits_to_axes_box=True,
    )

    if draw_panel_label:
        ax.text(
            0.02,
            0.98,
            "(a)",
            transform=ax.transAxes,
            fontsize=palette.panel_label_fontsize,
            fontweight="bold",
            fontfamily="serif",
            color=palette.panel_label_color,
            verticalalignment="top",
            horizontalalignment="left",
            zorder=30,
        )
    add_compass_rose(ax, cx=0.92, cy=0.88, zoom=0.13)
    add_segmented_scalebar_km(ax, palette=palette)
    ax.legend(
        handles=pin_handles,
        loc="lower left",
        fontsize=max(palette.legend_fontsize - 1, 7),
        frameon=True,
        facecolor=palette.legend_facecolor,
        edgecolor=palette.legend_edgecolor,
        title=LBL_LEGEND_TITLE_CUS,
        title_fontsize=palette.legend_fontsize,
    )


def _panel_overview_mg_state_cerrado_uc_pins(
    ax: Axes,
    *,
    state_focus: gpd.GeoDataFrame,
    biome_mask: gpd.GeoDataFrame,
    fires_biome: gpd.GeoDataFrame,
    uc_layer: gpd.GeoDataFrame,
    zoom_order: tuple[str, ...],
    colors_by_id: dict[str, str],
    labels_by_id: dict[str, str],
    palette: StudyAreaPalette,
    settings: StudySiteFigureSettings,
    draw_panel_label: bool = True,
) -> None:
    """Legacy overview: full MG polygon plus semi-transparent Cerrado fill."""
    target_crs = biome_mask.crs
    state_focus = state_focus.to_crs(target_crs)
    biome_mask = biome_mask.to_crs(target_crs)
    uc_layer = uc_layer.to_crs(target_crs)

    state_focus.plot(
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

    if settings.show_fires and not fires_biome.empty:
        fires_biome.plot(
            ax=ax,
            markersize=settings.overview_fire_size,
            color="#4d4d4d",
            alpha=settings.overview_fire_alpha,
            linewidth=0,
            zorder=3,
        )

    pin_handles: list[Line2D] = []
    for rank, aoi_id in enumerate(zoom_order):
        row = uc_layer[uc_layer["aoi_id"] == aoi_id]
        if row.empty:
            raise KeyError(f"AOI id {aoi_id!r} not found in uc_layer.")
        geom = row.geometry.iloc[0]
        color = colors_by_id[aoi_id]
        gpd.GeoSeries([geom], crs=target_crs).boundary.plot(
            ax=ax,
            color=color,
            linewidth=2.2,
            zorder=5,
        )
        ax_xy = _annotation_anchor_xy(geom)
        offs = settings.pin_offsets_points.get(aoi_id)
        if offs is None:
            dx, dy = _DEFAULT_PIN_OFFSETS_POINTS[
                rank % len(_DEFAULT_PIN_OFFSETS_POINTS)
            ]
        else:
            dx, dy = offs
        ax.annotate(
            labels_by_id[aoi_id],
            xy=ax_xy,
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=palette.legend_fontsize,
            fontfamily="serif",
            color="#111111",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#ffffff",
                edgecolor=color,
                linewidth=0.9,
                alpha=0.92,
            ),
            arrowprops=dict(arrowstyle="-", color=color, lw=1.0, shrinkA=0, shrinkB=2),
            zorder=12,
        )
        pin_handles.append(
            Line2D(
                [0], [0], color=color, lw=2.5, linestyle="-", label=labels_by_id[aoi_id]
            ),
        )

    _set_axes_geographic(
        ax,
        bounds=tuple(state_focus.total_bounds),
        palette=palette,
        fit_data_limits_to_axes_box=True,
    )
    if draw_panel_label:
        ax.text(
            0.02,
            0.98,
            "(a)",
            transform=ax.transAxes,
            fontsize=palette.panel_label_fontsize,
            fontweight="bold",
            fontfamily="serif",
            color=palette.panel_label_color,
            verticalalignment="top",
            horizontalalignment="left",
            zorder=30,
        )
    add_segmented_scalebar_km(ax, palette=palette)
    if pin_handles:
        ax.legend(
            handles=pin_handles,
            loc="lower left",
            fontsize=max(palette.legend_fontsize - 1, 7),
            frameon=True,
            facecolor=palette.legend_facecolor,
            edgecolor=palette.legend_edgecolor,
            title=LBL_LEGEND_TITLE_CUS,
            title_fontsize=palette.legend_fontsize,
        )


def _panel_zoom_uc_buffer(
    ax: Axes,
    *,
    uc_row: gpd.GeoSeries,
    za_layer: gpd.GeoDataFrame,
    combined_geom,
    fires_proj: gpd.GeoDataFrame,
    layer_crs,
    color: str,
    short_label: str,
    panel_tag: str,
    palette: StudyAreaPalette,
    settings: StudySiteFigureSettings,
    za_fill_alpha: float = 0.09,
    show_north_arrow: bool = True,
    show_scalebar: bool = True,
    show_boundary_legend: bool = True,
) -> None:
    """Zoom axes: buffer zone tint (optional), conservation-unit boundary, optional fires."""
    uc_geom = uc_row.geometry

    za_match = za_layer[za_layer["aoi_id"] == uc_row["aoi_id"]]
    if not za_match.empty:
        za_geom = za_match.geometry.iloc[0]
        za_gs = gpd.GeoSeries([za_geom], crs=layer_crs)
        za_gs.plot(
            ax=ax, facecolor=color, edgecolor="none", alpha=za_fill_alpha, zorder=2
        )
        za_gs.boundary.plot(
            ax=ax, color=color, linewidth=1.25, linestyle="--", zorder=3
        )

    gpd.GeoSeries([uc_geom], crs=layer_crs).boundary.plot(
        ax=ax,
        color="#111111",
        linewidth=1.9,
        zorder=4,
    )

    fires_clip = fires_proj[fires_proj.geometry.within(combined_geom)]
    if settings.show_fires and not fires_clip.empty:
        fires_clip.plot(
            ax=ax,
            markersize=settings.zoom_fire_size,
            color="#cb181d",
            alpha=settings.zoom_fire_alpha,
            linewidth=0,
            zorder=5,
        )

    bounds = pad_xy_bounds(
        tuple(gpd.GeoSeries([combined_geom], crs=layer_crs).total_bounds),
        settings.zoom_pad_frac,
    )
    _set_axes_geographic(
        ax,
        bounds=bounds,
        palette=palette,
        pad_frac=0.0,
        fit_data_limits_to_axes_box=False,
    )
    if panel_tag:
        ax.text(
            0.02,
            0.98,
            panel_tag,
            transform=ax.transAxes,
            fontsize=palette.panel_label_fontsize,
            fontweight="bold",
            fontfamily="serif",
            color=palette.panel_label_color,
            verticalalignment="top",
            horizontalalignment="left",
            zorder=30,
        )
    if short_label:
        ax.set_title(
            short_label, fontsize=palette.legend_fontsize + 1, pad=6, fontfamily="serif"
        )

    if show_north_arrow:
        add_minimal_north_arrow(ax, palette=palette)
    if show_scalebar:
        add_segmented_scalebar_km(
            ax,
            palette=palette,
            use_axes_coords=True,
            axes_y_bottom=0.055,
            axes_x_right=settings.zoom_scale_axes_x_right,
            axes_bar_height=0.012,
            axes_x_left_min=settings.zoom_scale_axes_x_left_min,
            length_fraction=0.28,
        )

    if show_boundary_legend:
        handles = [
            Line2D([0], [0], color="#111111", lw=1.9, label=LBL_CU_BOUNDARY),
        ]
        if not za_match.empty:
            handles.append(
                Line2D(
                    [0], [0], color=color, lw=1.4, linestyle="--", label=LBL_BUFFER_ZONE
                ),
            )
        if settings.show_fires:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="None",
                    color="#cb181d",
                    markersize=7,
                    label=f"Fires (n={len(fires_clip):,})",
                )
            )

        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.02, 0.02),
            fontsize=max(palette.legend_fontsize - 2, 7),
            frameon=True,
            facecolor=palette.legend_facecolor,
            edgecolor=palette.legend_edgecolor,
        )


def _panel_zoom_dem_uc_buffer(
    ax: Axes,
    *,
    uc_row: gpd.GeoSeries,
    za_layer: gpd.GeoDataFrame,
    combined_geom,
    fires_proj: gpd.GeoDataFrame,
    layer_crs,
    dem_path: Path,
    color: str,
    short_label: str,
    panel_tag: str,
    palette: StudyAreaPalette,
    settings: StudySiteFigureSettings,
    show_north_arrow: bool = True,
    show_scalebar: bool = True,
    show_elevation_colorbar: bool = True,
    show_boundary_legend: bool = True,
    elevation_cbar_rect: Optional[tuple[float, float, float, float]] = None,
    elevation_colorbar_orientation: str = "horizontal",
    elevation_cbar_axes: Optional[Axes] = None,
    dem_max_display_pixels: int = _DEM_ZOOM_MAX_PX,
    za_line_color: Optional[str] = None,
    show_geographic_ticks: bool = True,
    fit_data_limits_to_axes_box: bool = False,
    window_pad_frac_x: Optional[float] = None,
    window_pad_frac_y: Optional[float] = None,
) -> None:
    """Terrain from Copernicus DEM; elevations outside UC ∪ ZA are masked (footprint only)."""
    import rasterio

    uc_geom = uc_row.geometry
    za_match = za_layer[za_layer["aoi_id"] == uc_row["aoi_id"]]

    with rasterio.open(dem_path) as src:
        if src.crs is None:
            raise RuntimeError(f"DEM at {dem_path} has no CRS.")
        dem_crs = src.crs

    gs_combined = gpd.GeoSeries([combined_geom], crs=layer_crs).to_crs(dem_crs)
    comb_bounds = tuple(gs_combined.total_bounds)
    pad_x = (
        window_pad_frac_x
        if window_pad_frac_x is not None
        else settings.zoom_pad_frac
    )
    pad_y = (
        window_pad_frac_y
        if window_pad_frac_y is not None
        else settings.zoom_pad_frac
    )
    if window_pad_frac_x is not None or window_pad_frac_y is not None:
        win_bounds = pad_xy_bounds_xy(comb_bounds, pad_x, pad_y)
    else:
        win_bounds = pad_xy_bounds(comb_bounds, settings.zoom_pad_frac)

    plot_raster, extent = _read_dem_window_masked(
        dem_path,
        window_bounds_projected=win_bounds,
        max_display_pixels=dem_max_display_pixels,
    )

    footprint_dem = gs_combined.iloc[0]
    plot_raster = _masked_dem_inside_footprint(plot_raster, extent, footprint_dem)

    finite = plot_raster.compressed()
    if finite.size == 0:
        raise RuntimeError(
            f"DEM at {dem_path} has no finite pixels inside UC ∪ ZA footprint for {uc_row.get('aoi_id')!r}."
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

    za_color = za_line_color if za_line_color is not None else color
    if not za_match.empty:
        za_geom = za_match.geometry.iloc[0]
        za_dem = gpd.GeoSeries([za_geom], crs=layer_crs).to_crs(dem_crs)
        za_dem.boundary.plot(
            ax=ax, color=za_color, linewidth=1.35, linestyle="--", zorder=3
        )

    gpd.GeoSeries([uc_geom], crs=layer_crs).to_crs(dem_crs).boundary.plot(
        ax=ax,
        color="#111111",
        linewidth=1.9,
        zorder=4,
    )

    fires_clip = fires_proj[fires_proj.geometry.within(combined_geom)]
    if settings.show_fires and not fires_clip.empty:
        fires_dem = fires_clip.to_crs(dem_crs)
        fires_dem.plot(
            ax=ax,
            markersize=settings.zoom_fire_size,
            color="#cb181d",
            alpha=settings.zoom_fire_alpha,
            linewidth=0,
            zorder=5,
        )

    if window_pad_frac_x is not None or window_pad_frac_y is not None:
        view_bounds = pad_xy_bounds_xy(comb_bounds, pad_x, pad_y)
    else:
        view_bounds = pad_xy_bounds(comb_bounds, settings.zoom_pad_frac)
    _set_axes_geographic(
        ax,
        bounds=view_bounds,
        palette=palette,
        pad_frac=0.0,
        fit_data_limits_to_axes_box=fit_data_limits_to_axes_box,
        show_degree_ticks=show_geographic_ticks,
    )
    if not show_geographic_ticks:
        ax.tick_params(
            left=False,
            bottom=False,
            right=False,
            top=False,
            labelleft=False,
            labelbottom=False,
            labelright=False,
            labeltop=False,
        )
    if panel_tag:
        ax.text(
            0.02,
            0.98,
            panel_tag,
            transform=ax.transAxes,
            fontsize=palette.panel_label_fontsize,
            fontweight="bold",
            fontfamily="serif",
            color=palette.panel_label_color,
            verticalalignment="top",
            horizontalalignment="left",
            zorder=30,
        )
    if short_label:
        ax.set_title(
            short_label, fontsize=palette.legend_fontsize + 1, pad=6, fontfamily="serif"
        )

    if show_north_arrow:
        add_minimal_north_arrow(ax, palette=palette, cx=0.93, cy=0.90)

    if show_elevation_colorbar:
        orient = elevation_colorbar_orientation.strip().lower()
        if orient == "vertical":
            if elevation_cbar_axes is not None:
                cax = elevation_cbar_axes
            else:
                from mpl_toolkits.axes_grid1 import make_axes_locatable

                divider = make_axes_locatable(ax)
                cax = divider.append_axes("right", size="5%", pad=0.14)
            cbar = ax.figure.colorbar(img, cax=cax, orientation="vertical")
            cbar.ax.set_title(
                "Elevation\n(m)",
                fontsize=max(palette.legend_fontsize - 1, 8),
                pad=5,
                fontfamily="serif",
            )
            cbar.ax.tick_params(labelsize=max(palette.tick_fontsize - 1, 7))
            cbar.update_normal(img)
        else:
            cbar_rect = elevation_cbar_rect or (0.035, 0.13, 0.52, 0.028)
            cax = ax.inset_axes(list(cbar_rect))
            cbar = ax.figure.colorbar(img, cax=cax, orientation="horizontal")
            cbar.set_label(
                "Elevation (m)",
                fontsize=max(palette.legend_fontsize - 1, 8),
                labelpad=2,
            )
            cbar.ax.tick_params(labelsize=max(palette.tick_fontsize - 1, 7))
            cbar.update_normal(img)

    if show_scalebar:
        add_segmented_scalebar_km(
            ax,
            palette=palette,
            use_axes_coords=True,
            axes_y_bottom=0.048,
            axes_x_right=settings.zoom_scale_axes_x_right,
            axes_bar_height=0.012,
            axes_x_left_min=settings.zoom_scale_axes_x_left_min,
            length_fraction=0.28,
        )

    if show_boundary_legend:
        handles = [
            Line2D([0], [0], color="#111111", lw=1.9, label=LBL_CU_BOUNDARY),
        ]
        if not za_match.empty:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=za_color,
                    lw=1.4,
                    linestyle="--",
                    label=LBL_BUFFER_ZONE,
                ),
            )
        if settings.show_fires:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="None",
                    color="#cb181d",
                    markersize=7,
                    label=f"Fires (n={len(fires_clip):,})",
                ),
            )

        ax.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(0.02, 0.02),
            fontsize=max(palette.legend_fontsize - 2, 7),
            frameon=True,
            facecolor=palette.legend_facecolor,
            edgecolor=palette.legend_edgecolor,
        )


def _aoi_locator_panel_layout(settings: StudySiteAOILocatorSettings) -> _AOILocatorPanelLayout:
    """Two equal-width map cards plus a slim elevation colour bar on the right."""
    y0 = 0.085
    map_h = 0.84
    lon_pad = 0.026
    gap = 0.006
    x0 = 0.025
    cbar_w = 0.012
    cbar_gap = 0.004

    max_map_w = (0.965 - x0 - gap - cbar_gap - cbar_w) / 2.0
    map_w = min(settings.panel_map_width_frac, max_map_w)
    left_map = (x0, y0 + lon_pad, map_w, map_h)
    right_x = x0 + map_w + gap
    right_map = (right_x, y0 + lon_pad, map_w, map_h)
    left_lon = (x0, y0, map_w, lon_pad)
    right_cbar = (right_x + map_w + cbar_gap, y0 + lon_pad, cbar_w, map_h)

    return _AOILocatorPanelLayout(
        left_map=left_map,
        right_map=right_map,
        left_lon=left_lon,
        right_cbar=right_cbar,
    )


def _apply_overview_y_degree_ticks(
    ax: Axes, palette: StudyAreaPalette, *, n_ticks: int = 4
) -> None:
    """Latitude labels on the map spine (outside the neatline, tight padding)."""
    ax.yaxis.set_major_locator(MaxNLocator(n_ticks))
    ax.yaxis.set_major_formatter(_deg_formatter("lat"))
    ax.tick_params(
        axis="y",
        which="major",
        left=True,
        labelleft=True,
        right=False,
        labelright=False,
        bottom=False,
        labelbottom=False,
        top=False,
        direction="out",
        pad=2,
        length=2,
        labelsize=palette.tick_fontsize,
    )


def _apply_overview_lon_degree_ticks(
    ax_map: Axes,
    ax_lon: Axes,
    palette: StudyAreaPalette,
    *,
    n_ticks: int = 4,
) -> None:
    """Longitude labels clipped to the map x limits (no stray ticks outside the card)."""
    fig = ax_map.figure
    fig.canvas.draw()
    map_pos = ax_map.get_position()
    lon_pos = ax_lon.get_position()
    ax_lon.set_position((map_pos.x0, lon_pos.y0, map_pos.width, lon_pos.height))

    lo, hi = ax_map.get_xlim()
    ax_lon.set_xlim(lo, hi)
    locator = MaxNLocator(nbins=n_ticks, prune="both")
    tick_vals = locator.tick_values(lo, hi)
    span = max(hi - lo, 1e-9)
    edge_pad = 0.025 * span
    tick_vals = tick_vals[(tick_vals >= lo + edge_pad) & (tick_vals <= hi - edge_pad)]
    if tick_vals.size < 2:
        tick_vals = np.linspace(lo, hi, n_ticks + 2)[1:-1]
    ax_lon.xaxis.set_major_locator(FixedLocator(tick_vals))
    ax_lon.xaxis.set_major_formatter(_deg_formatter("lon"))
    ax_lon.tick_params(
        axis="x",
        labelbottom=True,
        bottom=False,
        labelsize=palette.tick_fontsize,
        length=0,
        pad=1,
    )
    ax_lon.tick_params(axis="y", left=False, labelleft=False, right=False)
    for label in ax_lon.get_xticklabels():
        label.set_verticalalignment("top")
        label.set_clip_on(True)
        label.set_horizontalalignment("center")
    ax_lon.set_clip_on(True)
    for spine in ax_lon.spines.values():
        spine.set_visible(False)
    ax_lon.patch.set_alpha(0.0)


def _add_aoi_locator_overview_axes(
    fig: Figure,
    layout: _AOILocatorPanelLayout,
) -> tuple[Axes, Axes]:
    """Map axes plus a bottom strip for longitude labels only (not sharex-linked)."""
    ax_map = fig.add_axes(layout.left_map)
    ax_lon = fig.add_axes(layout.left_lon)
    ax_map.tick_params(
        left=False,
        labelleft=False,
        bottom=False,
        labelbottom=False,
        right=False,
        top=False,
    )
    ax_map.set_clip_on(True)
    return ax_map, ax_lon


def _plot_aoi_locator_overview_panel(
    ax: Axes,
    *,
    biome_mask: gpd.GeoDataFrame,
    uc_layer: gpd.GeoDataFrame,
    combined_layer: gpd.GeoDataFrame,
    zoom_order: tuple[str, ...],
    target_aoi_id: str,
    target_color: str,
    target_label: str,
    cerrado_fill_facecolor: str,
    cerrado_outline_linewidth: float,
    palette: StudyAreaPalette,
    show_panel_label: bool = False,
) -> tuple[float, float, float, float]:
    """Cerrado-MG locator (overview style) with one AOI highlighted and a red callout box."""
    target_crs = biome_mask.crs
    biome_mask = biome_mask.to_crs(target_crs)
    uc_layer = uc_layer.to_crs(target_crs)
    combined_layer = combined_layer.to_crs(target_crs)

    draw_solid_study_area(
        ax,
        biome_mask,
        facecolor=cerrado_fill_facecolor,
        edgecolor="none",
        linewidth=0.0,
        zorder=2,
    )
    draw_admin_outline(
        ax,
        biome_mask,
        edgecolor="#111111",
        linewidth=cerrado_outline_linewidth,
        zorder=14,
    )

    for rank, aoi_id in enumerate(zoom_order):
        row = uc_layer[uc_layer["aoi_id"] == aoi_id]
        if row.empty:
            continue
        geom = row.geometry.iloc[0]
        if aoi_id == target_aoi_id:
            color = target_color
            lw = 2.2
            zorder = 10
        else:
            color = "#9a9a9a"
            lw = 0.85
            zorder = 6
        gpd.GeoSeries([geom], crs=target_crs).boundary.plot(
            ax=ax,
            color=color,
            linewidth=lw,
            zorder=zorder,
        )

    target_combined = combined_layer[combined_layer["aoi_id"] == target_aoi_id]
    if target_combined.empty:
        raise KeyError(f"AOI id {target_aoi_id!r} not found in combined_layer.")
    callout_bounds = pad_xy_bounds(tuple(target_combined.total_bounds), 0.55)
    minx, miny, maxx, maxy = callout_bounds
    ax.add_patch(
        Rectangle(
            (minx, miny),
            maxx - minx,
            maxy - miny,
            fill=False,
            edgecolor="#d7301f",
            linewidth=1.05,
            zorder=11,
        )
    )

    biome_bounds = pad_xy_bounds(tuple(biome_mask.total_bounds), 0.005)
    _set_axes_geographic(
        ax,
        bounds=biome_bounds,
        palette=palette,
        pad_frac=0.0,
        fit_data_limits_to_axes_box=True,
        show_degree_ticks=False,
    )

    if show_panel_label:
        ax.text(
            0.02,
            0.98,
            "(a)",
            transform=ax.transAxes,
            fontsize=palette.panel_label_fontsize,
            fontweight="bold",
            fontfamily="serif",
            va="top",
            ha="left",
            color=palette.panel_label_color,
            zorder=30,
        )

    add_compass_rose(ax, cx=0.92, cy=0.88, zoom=0.13)
    add_segmented_scalebar_km(ax, palette=palette)
    pin_handles = [
        Line2D(
            [0],
            [0],
            color="#111111",
            lw=cerrado_outline_linewidth,
            label=LBL_STUDY_EXTENT,
        ),
    ]
    ax.legend(
        handles=pin_handles,
        loc="lower left",
        fontsize=max(palette.legend_fontsize - 1, 7),
        frameon=True,
        facecolor=palette.legend_facecolor,
        edgecolor=palette.legend_edgecolor,
        title=LBL_LEGEND_TITLE_CUS,
        title_fontsize=palette.legend_fontsize,
    )
    return callout_bounds


def _plot_aoi_locator_local_panel(
    ax: Axes,
    *,
    uc_row: gpd.GeoSeries,
    za_layer: gpd.GeoDataFrame,
    combined_geom,
    layer_crs,
    label: str,
    palette: StudyAreaPalette,
    pad_frac: float,
) -> None:
    """Small local zoom showing the UC within its buffer-zone context."""
    aoi_id = str(uc_row["aoi_id"])
    za_match = za_layer[za_layer["aoi_id"] == aoi_id]
    if not za_match.empty:
        za_match.plot(
            ax=ax,
            facecolor="#d9f0a3",
            edgecolor="none",
            alpha=0.80,
            zorder=2,
        )
        za_match.boundary.plot(
            ax=ax,
            color="#525252",
            linewidth=1.1,
            linestyle="--",
            zorder=4,
        )

    gpd.GeoSeries([uc_row.geometry], crs=layer_crs).plot(
        ax=ax,
        facecolor="#78c679",
        edgecolor="#111111",
        linewidth=1.3,
        alpha=0.95,
        zorder=5,
    )

    bounds = pad_xy_bounds(
        tuple(gpd.GeoSeries([combined_geom], crs=layer_crs).total_bounds), pad_frac
    )
    _set_axes_geographic(
        ax,
        bounds=bounds,
        palette=palette,
        pad_frac=0.0,
        fit_data_limits_to_axes_box=True,
    )
    ax.tick_params(labelleft=False, labelbottom=False)
    ax.text(
        0.02,
        0.98,
        "(b)",
        transform=ax.transAxes,
        fontsize=palette.panel_label_fontsize,
        fontweight="bold",
        fontfamily="serif",
        va="top",
        ha="left",
        color=palette.panel_label_color,
        zorder=30,
    )
    ax.text(
        0.50,
        0.50,
        label,
        transform=ax.transAxes,
        fontsize=max(palette.legend_fontsize, 9),
        fontfamily="serif",
        fontweight="bold",
        ha="center",
        va="center",
        color="#111111",
        bbox=dict(
            boxstyle="round,pad=0.24",
            facecolor="#ffffff",
            edgecolor="#737373",
            linewidth=0.8,
            alpha=0.88,
        ),
        zorder=20,
    )


def _plot_aoi_locator_mask_panel(
    ax: Axes,
    *,
    uc_row: gpd.GeoSeries,
    za_layer: gpd.GeoDataFrame,
    combined_geom,
    layer_crs,
    palette: StudyAreaPalette,
    pad_frac: float,
    show_panel_label: bool = False,
) -> None:
    """Large right-side AOI mask panel (UC plus buffer zone, no satellite backdrop)."""
    aoi_id = str(uc_row["aoi_id"])
    za_match = za_layer[za_layer["aoi_id"] == aoi_id]

    gpd.GeoSeries([combined_geom], crs=layer_crs).plot(
        ax=ax,
        facecolor="#edf8b1",
        edgecolor="none",
        alpha=1.0,
        zorder=1,
    )
    if not za_match.empty:
        za_match.boundary.plot(
            ax=ax,
            color="#525252",
            linewidth=1.35,
            linestyle="--",
            zorder=4,
        )

    gpd.GeoSeries([uc_row.geometry], crs=layer_crs).plot(
        ax=ax,
        facecolor="#78c679",
        edgecolor="#111111",
        linewidth=1.55,
        alpha=0.98,
        zorder=5,
    )

    bounds = pad_xy_bounds(
        tuple(gpd.GeoSeries([combined_geom], crs=layer_crs).total_bounds), pad_frac
    )
    _set_axes_geographic(
        ax,
        bounds=bounds,
        palette=palette,
        pad_frac=0.0,
        n_ticks=4,
        fit_data_limits_to_axes_box=True,
    )
    ax.set_anchor("C")
    ax.xaxis.set_major_formatter(_deg_min_formatter("lon"))
    ax.yaxis.set_major_formatter(_deg_min_formatter("lat"))
    ax.tick_params(
        axis="x",
        top=True,
        labeltop=True,
        bottom=True,
        labelbottom=False,
        pad=3,
    )
    ax.tick_params(
        axis="y",
        left=False,
        labelleft=False,
        right=True,
        labelright=True,
        pad=4,
    )
    if show_panel_label:
        ax.text(
            0.02,
            0.98,
            "(c)",
            transform=ax.transAxes,
            fontsize=palette.panel_label_fontsize,
            fontweight="bold",
            fontfamily="serif",
            va="top",
            ha="left",
            color=palette.panel_label_color,
            zorder=30,
        )

    add_compass_rose(ax, cx=0.085, cy=0.84, zoom=0.11)
    add_segmented_scalebar_km(
        ax,
        palette=palette,
        use_axes_coords=True,
        axes_y_bottom=0.055,
        axes_x_right=0.91,
        axes_x_left_min=0.55,
        axes_bar_height=0.012,
        length_fraction=0.30,
    )

    handles = [
        Patch(
            facecolor="#78c679",
            edgecolor="#111111",
            linewidth=1.2,
            label="Conservation Unit",
        ),
        Patch(
            facecolor="#edf8b1",
            edgecolor="#525252",
            linewidth=1.1,
            linestyle="--",
            label="Buffer zone",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        fontsize=max(palette.legend_fontsize, 9),
        title="Legend:",
        title_fontsize=max(palette.legend_fontsize + 2, 11),
        frameon=True,
        facecolor=palette.legend_facecolor,
        edgecolor=palette.legend_edgecolor,
    )


def _plot_aoi_locator_dem_panel(
    ax: Axes,
    cbar_ax: Axes,
    *,
    uc_row: gpd.GeoSeries,
    za_layer: gpd.GeoDataFrame,
    combined_geom,
    layer_crs,
    dem_path: Path,
    palette: StudyAreaPalette,
    dem_settings: StudySiteFigureSettings,
    locator_settings: StudySiteAOILocatorSettings,
) -> None:
    """Live DEM zoom for locator right panel (equal aspect, no geographic ticks)."""
    plot_crs = str(layer_crs)
    fires_empty = _empty_point_geodataframe(plot_crs)
    pad = locator_settings.zoom_pad_frac
    _panel_zoom_dem_uc_buffer(
        ax,
        uc_row=uc_row,
        za_layer=za_layer,
        combined_geom=combined_geom,
        fires_proj=fires_empty,
        layer_crs=layer_crs,
        dem_path=dem_path,
        color="#111111",
        short_label="",
        panel_tag="",
        palette=palette,
        settings=dem_settings,
        show_north_arrow=True,
        show_scalebar=True,
        show_elevation_colorbar=True,
        show_boundary_legend=True,
        elevation_colorbar_orientation="vertical",
        elevation_cbar_axes=cbar_ax,
        dem_max_display_pixels=locator_settings.dem_max_pixels,
        za_line_color=locator_settings.buffer_zone_line_color,
        show_geographic_ticks=False,
        fit_data_limits_to_axes_box=True,
        window_pad_frac_x=pad * 0.95,
        window_pad_frac_y=pad * 0.65,
    )
    ax.set_aspect("equal", adjustable="datalim")


def plot_aoi_locator_figure(
    *,
    biome_mask: gpd.GeoDataFrame,
    uc_layer: gpd.GeoDataFrame,
    za_layer: gpd.GeoDataFrame,
    combined_layer: gpd.GeoDataFrame,
    dem_path: Path,
    dem_settings: StudySiteFigureSettings,
    aoi_id: str,
    settings: StudySiteAOILocatorSettings,
    palette: Optional[StudyAreaPalette] = None,
) -> Figure:
    """Publication-style locator: Cerrado-MG overview and live DEM zoom panel."""
    plt.rcParams.update(eda_serif_rcparams())
    pal = palette or StudyAreaPalette()
    plot_crs = biome_mask.crs.to_string()
    biome_mask = biome_mask.to_crs(plot_crs)
    uc_layer = uc_layer.to_crs(plot_crs)
    za_layer = za_layer.to_crs(plot_crs)
    combined_layer = combined_layer.to_crs(plot_crs)

    uc_match = uc_layer[uc_layer["aoi_id"] == aoi_id]
    comb_match = combined_layer[combined_layer["aoi_id"] == aoi_id]
    if uc_match.empty or comb_match.empty:
        raise KeyError(f"AOI id {aoi_id!r} not found in loaded AOI layers.")
    uc_row = uc_match.iloc[0]
    combined_geom = comb_match.iloc[0].geometry

    colors = qualitative_colors(len(settings.zoom_panel_order))
    colors_by_id = {
        aid: colors[i] for i, aid in enumerate(settings.zoom_panel_order)
    }

    layout = _aoi_locator_panel_layout(settings)
    fig = plt.figure(figsize=settings.figsize, facecolor=pal.background_color)
    ax_overview, ax_lon = _add_aoi_locator_overview_axes(fig, layout)
    ax_dem = fig.add_axes(layout.right_map)
    ax_cbar = fig.add_axes(layout.right_cbar)

    callout_bounds = _plot_aoi_locator_overview_panel(
        ax_overview,
        biome_mask=biome_mask,
        uc_layer=uc_layer,
        combined_layer=combined_layer,
        zoom_order=settings.zoom_panel_order,
        target_aoi_id=aoi_id,
        target_color=colors_by_id[aoi_id],
        target_label=settings.aoi_labels[aoi_id],
        cerrado_fill_facecolor=settings.cerrado_fill_facecolor,
        cerrado_outline_linewidth=settings.cerrado_outline_linewidth,
        palette=pal,
        show_panel_label=False,
    )
    _plot_aoi_locator_dem_panel(
        ax_dem,
        ax_cbar,
        uc_row=uc_row,
        za_layer=za_layer,
        combined_geom=combined_geom,
        layer_crs=uc_layer.crs,
        dem_path=dem_path,
        palette=pal,
        dem_settings=dem_settings,
        locator_settings=settings,
    )

    fig.canvas.draw_idle()
    ax_overview.set_position(layout.left_map)
    ax_lon.set_position(layout.left_lon)
    ax_dem.set_position(layout.right_map)
    ax_dem.set_aspect("equal", adjustable="datalim")
    ax_cbar.set_position(layout.right_cbar)
    _apply_overview_y_degree_ticks(ax_overview, pal)
    _apply_overview_lon_degree_ticks(ax_overview, ax_lon, pal)

    x0, y0, x1, y1 = callout_bounds
    for xy_a, xy_b in [((x1, y1), (0.0, 0.98)), ((x1, y0), (0.0, 0.02))]:
        fig.add_artist(
            ConnectionPatch(
                xyA=xy_a,
                coordsA=ax_overview.transData,
                xyB=xy_b,
                coordsB=ax_dem.transAxes,
                arrowstyle="-",
                linewidth=0.85,
                color="#4d4d4d",
                zorder=2,
            )
        )

    return fig


def plot_study_site_elevation_facets_figure(
    *,
    states: Optional[gpd.GeoDataFrame],
    state_focus: Optional[gpd.GeoDataFrame],
    biome_mask: gpd.GeoDataFrame,
    fires: gpd.GeoDataFrame,
    uc_layer: gpd.GeoDataFrame,
    za_layer: gpd.GeoDataFrame,
    combined_layer: gpd.GeoDataFrame,
    dem_path: Path,
    settings: StudySiteFigureSettings,
    palette: Optional[StudyAreaPalette] = None,
    suptitle: Optional[str] = None,
) -> tuple[Figure, dict[str, Axes]]:
    """Wide **(a)** on top; each AOI on its own row as **vector | DEM** (DEM masked to UC ∪ ZA)."""
    _ = states

    plt.rcParams.update(eda_serif_rcparams())
    pal = palette or StudyAreaPalette()
    plot_crs = biome_mask.crs.to_string()

    biome_mask = biome_mask.to_crs(plot_crs)
    uc_layer = uc_layer.to_crs(plot_crs)
    za_layer = za_layer.to_crs(plot_crs)
    combined_layer = combined_layer.to_crs(plot_crs)

    if fires.empty:
        fires_proj = _empty_point_geodataframe(plot_crs)
    else:
        fires_proj = fires.to_crs(plot_crs)

    biome_union = biome_mask.geometry.union_all()
    fires_biome = fires_proj[fires_proj.geometry.within(biome_union)].copy()

    zoom_order = settings.zoom_panel_order
    n_zoom = len(zoom_order)
    colors = qualitative_colors(n_zoom)
    colors_by_id = {aid: colors[i] for i, aid in enumerate(zoom_order)}
    labels_by_id = {aid: settings.aoi_labels[aid] for aid in zoom_order}

    fig = plt.figure(figsize=settings.figsize, facecolor=pal.background_color)
    hr_top = float(settings.overview_height_ratio)
    gs_outer = fig.add_gridspec(
        nrows=1 + n_zoom,
        ncols=1,
        height_ratios=[hr_top] + [1.0] * n_zoom,
        hspace=0.14,
        left=0.055,
        right=0.975,
        top=0.94,
        bottom=0.05,
    )

    ax_a = fig.add_subplot(gs_outer[0, 0])
    axes_out: dict[str, Axes] = {"a": ax_a}

    if settings.overview_mode == "cerrado_only":
        _panel_overview_cerrado_only_uc_pins(
            ax_a,
            biome_mask=biome_mask,
            fires_biome=fires_biome,
            uc_layer=uc_layer,
            zoom_order=zoom_order,
            colors_by_id=colors_by_id,
            labels_by_id=labels_by_id,
            palette=pal,
            settings=settings,
        )
    else:
        if state_focus is None:
            raise ValueError(
                "overview_mode mg_state_cerrado requires state_focus geometry."
            )
        _panel_overview_mg_state_cerrado_uc_pins(
            ax_a,
            state_focus=state_focus,
            biome_mask=biome_mask,
            fires_biome=fires_biome,
            uc_layer=uc_layer,
            zoom_order=zoom_order,
            colors_by_id=colors_by_id,
            labels_by_id=labels_by_id,
            palette=pal,
            settings=settings,
        )

    for idx, aoi_id in enumerate(zoom_order):
        uc_row = uc_layer[uc_layer["aoi_id"] == aoi_id].iloc[0]
        comb_row = combined_layer[combined_layer["aoi_id"] == aoi_id].iloc[0]
        combined_geom = comb_row.geometry

        tag_row = chr(ord("b") + idx)
        gs_pair = gs_outer[1 + idx, 0].subgridspec(1, 2, wspace=0.055)

        ax_vec = fig.add_subplot(gs_pair[0, 0])
        ax_dem = fig.add_subplot(gs_pair[0, 1])
        axes_out[f"{tag_row}_vec"] = ax_vec
        axes_out[f"{tag_row}_dem"] = ax_dem

        _panel_zoom_uc_buffer(
            ax_vec,
            uc_row=uc_row,
            za_layer=za_layer,
            combined_geom=combined_geom,
            fires_proj=fires_proj,
            layer_crs=uc_layer.crs,
            color=colors_by_id[aoi_id],
            short_label=labels_by_id[aoi_id],
            panel_tag=f"({tag_row})",
            palette=pal,
            settings=settings,
            show_north_arrow=False,
            show_scalebar=False,
            show_boundary_legend=True,
        )

        _panel_zoom_dem_uc_buffer(
            ax_dem,
            uc_row=uc_row,
            za_layer=za_layer,
            combined_geom=combined_geom,
            fires_proj=fires_proj,
            layer_crs=uc_layer.crs,
            dem_path=dem_path,
            color=colors_by_id[aoi_id],
            short_label="",
            panel_tag="",
            palette=pal,
            settings=settings,
            show_north_arrow=True,
            show_scalebar=True,
            show_elevation_colorbar=True,
            show_boundary_legend=False,
            elevation_cbar_rect=(0.035, 0.14, 0.54, 0.028),
        )

    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontfamily="serif", y=0.985)

    logger.info(
        "Study-site elevation-facets figure: 1 overview + %d AOI rows (vector | DEM).",
        n_zoom,
    )
    return fig, axes_out


_STUDY_SITE_INDIV_EXPORT_README = """study-site individual exports (no composite panel letters).

overview_basename
  Cerrado-in-MG footprint with conservation-unit pins (same style as composite panel a).

zoom_subdir/{aoi_id}_vector.png
  UC boundary, buffer zone tint, optional fires; scale bar and north arrow on map.

zoom_subdir/{aoi_id}_elevation.png
  Copernicus DEM masked to UC union ZA; elevation colour scale on the right; higher raster cap than composite.

"""


def _render_study_site_individual_exports(
    *,
    exp: StudySiteIndividualExportSettings,
    settings: StudySiteFigureSettings,
    palette: StudyAreaPalette,
    biome_mask: gpd.GeoDataFrame,
    fires_proj: gpd.GeoDataFrame,
    uc_layer: gpd.GeoDataFrame,
    za_layer: gpd.GeoDataFrame,
    combined_layer: gpd.GeoDataFrame,
    dem_path: Path,
    state_focus: Optional[gpd.GeoDataFrame],
) -> list[Path]:
    """Write overview plus per-AOI vector and DEM PNGs (no a,b,c labels)."""
    plt.rcParams.update(eda_serif_rcparams())
    plot_crs = biome_mask.crs.to_string()

    biome_mask = biome_mask.to_crs(plot_crs)
    uc_layer = uc_layer.to_crs(plot_crs)
    za_layer = za_layer.to_crs(plot_crs)
    combined_layer = combined_layer.to_crs(plot_crs)
    if fires_proj.empty:
        fires_use = _empty_point_geodataframe(plot_crs)
    else:
        fires_use = fires_proj.to_crs(plot_crs)

    biome_union = biome_mask.geometry.union_all()
    fires_biome = fires_use[fires_use.geometry.within(biome_union)].copy()

    zoom_order = settings.zoom_panel_order
    n_zoom = len(zoom_order)
    colors = qualitative_colors(n_zoom)
    colors_by_id = {aid: colors[i] for i, aid in enumerate(zoom_order)}
    labels_by_id = {aid: settings.aoi_labels[aid] for aid in zoom_order}

    exp.output_dir.mkdir(parents=True, exist_ok=True)
    zoom_dir = exp.output_dir / exp.zoom_subdir
    zoom_dir.mkdir(parents=True, exist_ok=True)

    readme_path = exp.output_dir / "README.txt"
    readme_path.write_text(_STUDY_SITE_INDIV_EXPORT_README, encoding="utf-8")

    written: list[Path] = [readme_path]

    fig_o = plt.figure(figsize=exp.overview_figsize, facecolor=palette.background_color)
    ax_o = fig_o.add_subplot(111)
    if settings.overview_mode == "cerrado_only":
        _panel_overview_cerrado_only_uc_pins(
            ax_o,
            biome_mask=biome_mask,
            fires_biome=fires_biome,
            uc_layer=uc_layer,
            zoom_order=zoom_order,
            colors_by_id=colors_by_id,
            labels_by_id=labels_by_id,
            palette=palette,
            settings=settings,
            draw_panel_label=False,
        )
    else:
        if state_focus is None:
            raise ValueError(
                "overview_mode mg_state_cerrado requires state_focus geometry."
            )
        _panel_overview_mg_state_cerrado_uc_pins(
            ax_o,
            state_focus=state_focus,
            biome_mask=biome_mask,
            fires_biome=fires_biome,
            uc_layer=uc_layer,
            zoom_order=zoom_order,
            colors_by_id=colors_by_id,
            labels_by_id=labels_by_id,
            palette=palette,
            settings=settings,
            draw_panel_label=False,
        )

    ov_out = exp.output_dir / exp.overview_basename
    fig_o.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig_o.savefig(ov_out, dpi=exp.dpi_overview, bbox_inches="tight", pad_inches=0.012)
    plt.close(fig_o)
    written.append(ov_out)
    logger.info("Wrote study-site overview export %s", ov_out)

    for aoi_id in zoom_order:
        uc_row = uc_layer[uc_layer["aoi_id"] == aoi_id].iloc[0]
        comb_row = combined_layer[combined_layer["aoi_id"] == aoi_id].iloc[0]
        combined_geom = comb_row.geometry

        fig_v = plt.figure(
            figsize=exp.zoom_vector_figsize, facecolor=palette.background_color
        )
        ax_v = fig_v.add_subplot(111)
        _panel_zoom_uc_buffer(
            ax_v,
            uc_row=uc_row,
            za_layer=za_layer,
            combined_geom=combined_geom,
            fires_proj=fires_use,
            layer_crs=uc_layer.crs,
            color=colors_by_id[aoi_id],
            short_label=labels_by_id[aoi_id],
            panel_tag="",
            palette=palette,
            settings=settings,
            show_north_arrow=True,
            show_scalebar=True,
            show_boundary_legend=True,
        )
        v_path = zoom_dir / f"{aoi_id}_vector.png"
        fig_v.savefig(
            v_path, dpi=exp.dpi_zoom_vector, bbox_inches="tight", pad_inches=0.035
        )
        plt.close(fig_v)
        written.append(v_path)
        logger.info("Wrote study-site vector zoom %s", v_path)

        fig_d = plt.figure(
            figsize=exp.zoom_dem_figsize, facecolor=palette.background_color
        )
        ax_d = fig_d.add_subplot(111)
        _panel_zoom_dem_uc_buffer(
            ax_d,
            uc_row=uc_row,
            za_layer=za_layer,
            combined_geom=combined_geom,
            fires_proj=fires_use,
            layer_crs=uc_layer.crs,
            dem_path=dem_path,
            color=colors_by_id[aoi_id],
            short_label=labels_by_id[aoi_id],
            panel_tag="",
            palette=palette,
            settings=settings,
            show_north_arrow=True,
            show_scalebar=True,
            show_elevation_colorbar=True,
            show_boundary_legend=False,
            elevation_colorbar_orientation="vertical",
            dem_max_display_pixels=exp.dem_max_pixels,
        )
        d_path = zoom_dir / f"{aoi_id}_elevation.png"
        fig_d.savefig(
            d_path, dpi=exp.dpi_zoom_dem, bbox_inches="tight", pad_inches=0.035
        )
        plt.close(fig_d)
        written.append(d_path)
        logger.info("Wrote study-site DEM zoom %s", d_path)

    return written


def plot_study_site_figure(
    *,
    states: Optional[gpd.GeoDataFrame],
    state_focus: Optional[gpd.GeoDataFrame],
    biome_mask: gpd.GeoDataFrame,
    fires: gpd.GeoDataFrame,
    uc_layer: gpd.GeoDataFrame,
    za_layer: gpd.GeoDataFrame,
    combined_layer: gpd.GeoDataFrame,
    settings: StudySiteFigureSettings,
    palette: Optional[StudyAreaPalette] = None,
    suptitle: Optional[str] = None,
) -> tuple[Figure, dict[str, Axes]]:
    """Compose the figure as one row: overview plus one zoom per ``zoom_panel_order`` entry."""
    _ = states

    plt.rcParams.update(eda_serif_rcparams())
    pal = palette or StudyAreaPalette()
    plot_crs = biome_mask.crs.to_string()

    biome_mask = biome_mask.to_crs(plot_crs)
    uc_layer = uc_layer.to_crs(plot_crs)
    za_layer = za_layer.to_crs(plot_crs)
    combined_layer = combined_layer.to_crs(plot_crs)

    if fires.empty:
        fires_proj = _empty_point_geodataframe(plot_crs)
    else:
        fires_proj = fires.to_crs(plot_crs)

    biome_union = biome_mask.geometry.union_all()
    fires_biome = fires_proj[fires_proj.geometry.within(biome_union)].copy()

    zoom_order = settings.zoom_panel_order
    n_zoom = len(zoom_order)
    colors = qualitative_colors(n_zoom)
    colors_by_id = {aid: colors[i] for i, aid in enumerate(zoom_order)}
    labels_by_id = {aid: settings.aoi_labels[aid] for aid in zoom_order}

    fig = plt.figure(figsize=settings.figsize, facecolor=pal.background_color)
    w0 = settings.overview_width_ratio
    width_ratios = [w0] + [1.0] * n_zoom
    gs = fig.add_gridspec(
        nrows=1,
        ncols=1 + n_zoom,
        width_ratios=width_ratios,
        wspace=0.09,
        left=0.04,
        right=0.98,
        top=0.92,
        bottom=0.12,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    axes_out: dict[str, Axes] = {"a": ax_a}

    if settings.overview_mode == "cerrado_only":
        _panel_overview_cerrado_only_uc_pins(
            ax_a,
            biome_mask=biome_mask,
            fires_biome=fires_biome,
            uc_layer=uc_layer,
            zoom_order=zoom_order,
            colors_by_id=colors_by_id,
            labels_by_id=labels_by_id,
            palette=pal,
            settings=settings,
        )
    else:
        if state_focus is None:
            raise ValueError(
                "overview_mode mg_state_cerrado requires state_focus geometry."
            )
        _panel_overview_mg_state_cerrado_uc_pins(
            ax_a,
            state_focus=state_focus,
            biome_mask=biome_mask,
            fires_biome=fires_biome,
            uc_layer=uc_layer,
            zoom_order=zoom_order,
            colors_by_id=colors_by_id,
            labels_by_id=labels_by_id,
            palette=pal,
            settings=settings,
        )

    for idx, aoi_id in enumerate(zoom_order):
        ax_z = fig.add_subplot(gs[0, idx + 1])
        tag = chr(ord("b") + idx)
        axes_out[tag] = ax_z
        panel_tag = f"({tag})"

        uc_row = uc_layer[uc_layer["aoi_id"] == aoi_id].iloc[0]
        comb_row = combined_layer[combined_layer["aoi_id"] == aoi_id].iloc[0]
        combined_geom = comb_row.geometry

        _panel_zoom_uc_buffer(
            ax_z,
            uc_row=uc_row,
            za_layer=za_layer,
            combined_geom=combined_geom,
            fires_proj=fires_proj,
            layer_crs=uc_layer.crs,
            color=colors_by_id[aoi_id],
            short_label=labels_by_id[aoi_id],
            panel_tag=panel_tag,
            palette=pal,
            settings=settings,
        )

    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontfamily="serif", y=0.985)

    if settings.show_fires:
        logger.info(
            "Study-site figure: %s fires inside Cerrado-MG mask.",
            f"{len(fires_biome):,}",
        )
    else:
        logger.info(
            "Study-site figure: regions only (%d conservation units in layout).",
            n_zoom,
        )
    return fig, axes_out


def _clip_fires_to_study_period(
    gdf: gpd.GeoDataFrame,
    period: Optional[dict[str, Any]],
) -> gpd.GeoDataFrame:
    """Keep rows whose ``date`` falls inside ``project.study_period`` inclusive."""
    if period is None or "date" not in gdf.columns:
        return gdf
    start_s = period.get("start")
    end_s = period.get("end")
    if start_s is None or end_s is None:
        return gdf
    start = pd.Timestamp(str(start_s))
    end = pd.Timestamp(str(end_s))
    dates = pd.to_datetime(gdf["date"])
    mask = (dates >= start) & (dates <= end)
    return gdf.loc[mask].copy()


def render_study_site_from_config(config_path: Path, *, dpi: int = 300) -> Path:
    """Load boundaries, AOIs, optional fires, and write the PNG declared in YAML."""
    root = project_root()
    payload = _load_yaml(config_path)
    settings = study_site_settings_from_yaml(payload, root)

    if settings.show_fires:
        assert settings.positives_path is not None
        if not settings.positives_path.exists():
            raise FileNotFoundError(
                f"Missing fire-points parquet {settings.positives_path}. "
                "Run `make refine-positives` through step 1 (or set fires_parquet_path)."
            )

    boundaries = BoundariesConfig.from_yaml(config_path, root)
    palette = StudyAreaPalette.from_dict(boundaries.palette)

    missing_vec = [
        p
        for p in (boundaries.output_geojson, boundaries.output_states_geojson)
        if not p.exists()
    ]
    if missing_vec:
        raise FileNotFoundError(
            "Missing vector inputs: "
            + ", ".join(str(p) for p in missing_vec)
            + ". Run `make fetch-boundaries`."
        )

    states = gpd.read_file(boundaries.output_states_geojson)
    state_focus = _state_focus_from_cached_states(states, boundaries.state_code)
    biome_mask = gpd.read_file(boundaries.output_geojson)

    if settings.show_fires and settings.positives_path is not None:
        fires = fires_geodataframe_from_parquet(settings.positives_path)
        fires = _clip_fires_to_study_period(
            fires, (payload.get("project") or {}).get("study_period")
        )
    else:
        fires = _empty_point_geodataframe(boundaries.target_crs)

    cnuc_shp = root / CNUC_DEFAULT_SHP
    cnuc_yaml = (payload.get("cnuc") or {}).get("shp_path")
    if cnuc_yaml:
        cnuc_shp = resolve_path(root, cnuc_yaml)

    aoi_specs = aoi_specs_from_yaml(payload)
    aois = load_aoi_layers(
        aoi_specs,
        cnuc_shp_path=cnuc_shp,
        raw_dir=root / "data" / "raw",
        target_crs=boundaries.target_crs,
    )

    zoom_ids = set(settings.zoom_panel_order)
    configured_ids = {s.aoi_id for s in aoi_specs}
    unknown = zoom_ids - configured_ids
    if unknown:
        raise KeyError(
            f"figures.study_site.zoom_panel_order contains ids not in aois.cnuc_codes: {sorted(unknown)}"
        )

    sf = state_focus if settings.overview_mode == "mg_state_cerrado" else None

    fig, _axes = plot_study_site_figure(
        states=states,
        state_focus=sf,
        biome_mask=biome_mask,
        fires=fires,
        uc_layer=aois.uc_layer,
        za_layer=aois.za_layer,
        combined_layer=aois.combined,
        settings=settings,
        palette=palette,
        suptitle=None,
    )

    settings.output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(settings.output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.035)
    logger.info("Wrote study-site figure to %s", settings.output_path)
    plt.close("all")
    return settings.output_path


def render_study_site_elevation_facets_from_config(
    config_path: Path, *, dpi: int = 300
) -> Path:
    """Write composite PNG and, when configured, individual overview / AOI PNGs (see YAML ``individual_exports``)."""
    root = project_root()
    payload = _load_yaml(config_path)
    settings = study_site_elevation_facets_merged_settings(payload, root)

    if settings.show_fires:
        assert settings.positives_path is not None
        if not settings.positives_path.exists():
            raise FileNotFoundError(
                f"Missing fire-points parquet {settings.positives_path}. "
                "Run `make refine-positives` through step 1 (or set fires_parquet_path)."
            )

    boundaries = BoundariesConfig.from_yaml(config_path, root)
    palette = StudyAreaPalette.from_dict(boundaries.palette)

    dem_path = boundaries.output_dem
    if not dem_path.exists():
        raise FileNotFoundError(
            f"Missing DEM raster {dem_path}. Run `make fetch-elevation` (or build the masked Copernicus DEM)."
        )

    missing_vec = [
        p
        for p in (boundaries.output_geojson, boundaries.output_states_geojson)
        if not p.exists()
    ]
    if missing_vec:
        raise FileNotFoundError(
            "Missing vector inputs: "
            + ", ".join(str(p) for p in missing_vec)
            + ". Run `make fetch-boundaries`."
        )

    states = gpd.read_file(boundaries.output_states_geojson)
    state_focus = _state_focus_from_cached_states(states, boundaries.state_code)
    biome_mask = gpd.read_file(boundaries.output_geojson)

    if settings.show_fires and settings.positives_path is not None:
        fires = fires_geodataframe_from_parquet(settings.positives_path)
        fires = _clip_fires_to_study_period(
            fires, (payload.get("project") or {}).get("study_period")
        )
    else:
        fires = _empty_point_geodataframe(boundaries.target_crs)

    cnuc_shp = root / CNUC_DEFAULT_SHP
    cnuc_yaml = (payload.get("cnuc") or {}).get("shp_path")
    if cnuc_yaml:
        cnuc_shp = resolve_path(root, cnuc_yaml)

    aoi_specs = aoi_specs_from_yaml(payload)
    aois = load_aoi_layers(
        aoi_specs,
        cnuc_shp_path=cnuc_shp,
        raw_dir=root / "data" / "raw",
        target_crs=boundaries.target_crs,
    )

    zoom_ids = set(settings.zoom_panel_order)
    configured_ids = {s.aoi_id for s in aoi_specs}
    unknown = zoom_ids - configured_ids
    if unknown:
        raise KeyError(
            "figures.study_site_elevation_facets zoom_panel_order contains ids not in aois.cnuc_codes: "
            f"{sorted(unknown)}"
        )

    sf = state_focus if settings.overview_mode == "mg_state_cerrado" else None

    ind = study_site_individual_exports_from_yaml(payload, root)

    if ind is None or ind.write_composite:
        fig, _axes = plot_study_site_elevation_facets_figure(
            states=states,
            state_focus=sf,
            biome_mask=biome_mask,
            fires=fires,
            uc_layer=aois.uc_layer,
            za_layer=aois.za_layer,
            combined_layer=aois.combined,
            dem_path=dem_path,
            settings=settings,
            palette=palette,
            suptitle=None,
        )
        settings.output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            settings.output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.035
        )
        logger.info(
            "Wrote study-site elevation-facets figure to %s", settings.output_path
        )
        plt.close("all")
        ret = settings.output_path
    else:
        ret = ind.output_dir

    if ind is not None:
        _render_study_site_individual_exports(
            exp=ind,
            settings=settings,
            palette=palette,
            biome_mask=biome_mask,
            fires_proj=fires,
            uc_layer=aois.uc_layer,
            za_layer=aois.za_layer,
            combined_layer=aois.combined,
            dem_path=dem_path,
            state_focus=sf,
        )

    return ret


def render_study_site_aoi_locator_figures_from_config(
    config_path: Path, *, dpi: int = 300
) -> Path:
    """Write one Cerrado-MG to DEM-zoom locator PNG for each configured AOI."""
    root = project_root()
    payload = _load_yaml(config_path)
    settings = study_site_aoi_locator_settings_from_yaml(payload, root)
    dem_settings = replace(
        study_site_elevation_facets_merged_settings(payload, root),
        zoom_pad_frac=settings.zoom_pad_frac,
        show_fires=False,
    )

    boundaries = BoundariesConfig.from_yaml(config_path, root)
    palette = StudyAreaPalette.from_dict(boundaries.palette)
    dem_path = boundaries.output_dem
    if not dem_path.exists():
        raise FileNotFoundError(
            f"Missing DEM raster {dem_path}. Run `make fetch-elevation`."
        )

    missing_vec = [
        p
        for p in (boundaries.output_geojson, boundaries.output_states_geojson)
        if not p.exists()
    ]
    if missing_vec:
        raise FileNotFoundError(
            "Missing vector inputs: "
            + ", ".join(str(p) for p in missing_vec)
            + ". Run `make fetch-boundaries`."
        )

    biome_mask = gpd.read_file(boundaries.output_geojson)

    cnuc_shp = root / CNUC_DEFAULT_SHP
    cnuc_yaml = (payload.get("cnuc") or {}).get("shp_path")
    if cnuc_yaml:
        cnuc_shp = resolve_path(root, cnuc_yaml)

    aoi_specs = aoi_specs_from_yaml(payload)
    aois = load_aoi_layers(
        aoi_specs,
        cnuc_shp_path=cnuc_shp,
        raw_dir=root / "data" / "raw",
        target_crs=boundaries.target_crs,
    )

    configured_ids = {s.aoi_id for s in aoi_specs}
    unknown = set(settings.zoom_panel_order) - configured_ids
    if unknown:
        raise KeyError(
            "figures.study_site_aoi_locators.zoom_panel_order contains ids not in "
            f"aois.cnuc_codes: {sorted(unknown)}"
        )

    settings.output_dir.mkdir(parents=True, exist_ok=True)
    for aoi_id in settings.zoom_panel_order:
        fig = plot_aoi_locator_figure(
            biome_mask=biome_mask,
            uc_layer=aois.uc_layer,
            za_layer=aois.za_layer,
            combined_layer=aois.combined,
            dem_path=dem_path,
            dem_settings=dem_settings,
            aoi_id=aoi_id,
            settings=settings,
            palette=palette,
        )
        out = settings.output_dir / f"{aoi_id}_locator.png"
        fig.savefig(out, dpi=dpi)
        plt.close(fig)
        logger.info("Wrote AOI locator figure %s", out)

    return settings.output_dir


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Render Cerrado-MG study-site conservation-unit figure."
    )
    p.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument(
        "--variant",
        choices=("study_site", "elevation_facets", "aoi_locators"),
        default="study_site",
        help=(
            "study_site: single-row UC composite (default). elevation_facets: "
            "composite plus YAML individual_exports folder. aoi_locators: one "
            "Cerrado-MG to elevation-zoom locator PNG per configured AOI."
        ),
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        if args.variant == "elevation_facets":
            render_study_site_elevation_facets_from_config(args.config, dpi=args.dpi)
        elif args.variant == "aoi_locators":
            render_study_site_aoi_locator_figures_from_config(args.config, dpi=args.dpi)
        else:
            render_study_site_from_config(args.config, dpi=args.dpi)
    except Exception:
        logger.exception("study_site_figure failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
