# src/visualization/multi_panel_geo.py
"""Geospatial helpers shared across multi-panel publication figures.

Small pure utilities only (GeoDataFrame construction, bounds padding, palettes).
Figure-specific layout lives next to each exporter (e.g. ``study_site_figure``).
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd


def fires_geodataframe_from_parquet(
    path: Path,
    *,
    lon_col: str = "lon",
    lat_col: str = "lat",
    crs: str = "EPSG:4326",
) -> gpd.GeoDataFrame:
    """Load BDQueimadas-style positive rows as point geometries."""
    df = pd.read_parquet(path)
    if lon_col not in df.columns or lat_col not in df.columns:
        raise KeyError(
            f"Parquet {path} needs columns {lon_col!r} and {lat_col!r}; "
            f"got {sorted(df.columns)}."
        )
    geo = gpd.points_from_xy(df[lon_col].astype(float), df[lat_col].astype(float))
    return gpd.GeoDataFrame(df, geometry=geo, crs=crs)


def pad_xy_bounds(
    bounds: tuple[float, float, float, float],
    pad_frac: float,
) -> tuple[float, float, float, float]:
    """Expand axis-aligned bounds by ``pad_frac`` of width and height."""
    return pad_xy_bounds_xy(bounds, pad_frac, pad_frac)


def pad_xy_bounds_xy(
    bounds: tuple[float, float, float, float],
    pad_frac_x: float,
    pad_frac_y: float,
) -> tuple[float, float, float, float]:
    """Expand bounds with independent horizontal and vertical padding fractions."""
    minx, miny, maxx, maxy = bounds
    dx = maxx - minx
    dy = maxy - miny
    px = pad_frac_x * dx
    py = pad_frac_y * dy
    return (minx - px, miny - py, maxx + px, maxy + py)


def qualitative_colors(n: int, *, cmap_name: str = "tab10") -> list[str]:
    """Return ``n`` distinct hex colours from a matplotlib qualitative map."""
    cmap = plt.get_cmap(cmap_name)
    ncol = int(cmap.N) if hasattr(cmap, "N") else 10
    out: list[str] = []
    for i in range(n):
        rgba = cmap(i % ncol)
        out.append(mcolors.to_hex(rgba))
    return out
