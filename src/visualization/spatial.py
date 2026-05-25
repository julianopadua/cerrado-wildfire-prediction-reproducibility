# src/visualization/spatial.py
"""Spatial probability maps over the AOI polygon with fire-spot overlay.

Default output is an interpolated predicted-probability surface (linear
triangulation in lon-lat) clipped to the union of the UC and ZA polygons.
``spatial_points.png`` keeps the scatter-of-test-points view. Stage 1
caveat: ERA5-Land is coarse, so the field may still look nearly flat inside a
small AOI; Stage 2 and later add spatial variation from surface covariates.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.interpolate import LinearNDInterpolator
from shapely import contains_xy
from shapely.ops import unary_union

from src.data.aoi_loader import (
    aoi_specs_from_yaml,
    load_aoi_layers,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

CNUC_DEFAULT_SHP = (
    "data/raw/cnuc/shapefiles/cnuc_2026_03_atualizado/" "cnuc_2026_03_atualizado.shp"
)

_GRID_N = 160


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "Makefile").exists() and (parent / "config" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


def _uc_za_subset(aois, *, aoi_id: str) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    uc_layer = aois.uc_layer[aois.uc_layer["aoi_id"] == aoi_id]
    za_layer = (
        aois.za_layer[aois.za_layer["aoi_id"] == aoi_id]
        if not aois.za_layer.empty
        else gpd.GeoDataFrame()
    )
    return uc_layer, za_layer


def _plot_basemap(
    ax: plt.Axes,
    *,
    uc_layer: gpd.GeoDataFrame,
    za_layer: gpd.GeoDataFrame,
) -> None:
    if not za_layer.empty:
        za_layer.plot(
            ax=ax,
            facecolor="#fef3c7",
            edgecolor="#b8860b",
            linestyle="--",
            linewidth=1.2,
            alpha=0.7,
        )
    if not uc_layer.empty:
        uc_layer.plot(
            ax=ax,
            facecolor="#d4f4dd",
            edgecolor="#2ca25f",
            linewidth=1.5,
            alpha=0.9,
        )


def _clip_union(uc_layer: gpd.GeoDataFrame, za_layer: gpd.GeoDataFrame):
    geoms: list[object] = []
    if not za_layer.empty:
        geoms.extend(za_layer.geometry.tolist())
    if not uc_layer.empty:
        geoms.extend(uc_layer.geometry.tolist())
    if not geoms:
        return None
    return unary_union(geoms)


def _fire_overlay(ax: plt.Axes, positives: pd.DataFrame) -> None:
    if positives.empty:
        return
    ax.scatter(
        positives["lon"],
        positives["lat"],
        marker="x",
        s=70,
        c="black",
        linewidths=1.5,
        label=f"observed fire (n={len(positives)})",
    )


def _render_point_scatter(
    *,
    stage: int,
    model_name: str,
    aoi_id: str,
    aoi_df: pd.DataFrame,
    uc_layer: gpd.GeoDataFrame,
    za_layer: gpd.GeoDataFrame,
    out_path: Path,
) -> None:
    norm = Normalize(vmin=0.0, vmax=1.0)
    with plt.rc_context(
        {
            "font.family": "serif",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, ax = plt.subplots(figsize=(8.5, 7.5))
        _plot_basemap(ax, uc_layer=uc_layer, za_layer=za_layer)
        ax.scatter(
            aoi_df["lon"],
            aoi_df["lat"],
            c=aoi_df["y_score"],
            cmap="RdYlGn_r",
            norm=norm,
            s=14,
            alpha=0.85,
            edgecolor="black",
            linewidth=0.2,
            label=f"test points (n={len(aoi_df)})",
        )
        positives = aoi_df[aoi_df["label"] == 1]
        _fire_overlay(ax, positives)
        cbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap="RdYlGn_r"),
            ax=ax,
            fraction=0.04,
            pad=0.02,
        )
        cbar.set_label("Predicted P(fire)")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(f"Stage {stage} | {model_name} | {aoi_id} (test points)")
        ax.legend(loc="upper right")
        ax.set_aspect("equal", adjustable="datalim")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    logger.info("wrote %s", out_path)


def _heatmap_grid(
    lon_pts: np.ndarray,
    lat_pts: np.ndarray,
    scores: np.ndarray,
    clip_poly,
    *,
    bounds: tuple[float, float, float, float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if len(lon_pts) < 3:
        return None
    try:
        interp = LinearNDInterpolator(
            np.column_stack([lon_pts, lat_pts]), scores, fill_value=np.nan
        )
    except Exception as exc:
        logger.warning("LinearNDInterpolator setup failed: %s", exc)
        return None

    if bounds is not None:
        minx, miny, maxx, maxy = bounds
    else:
        minx, miny = float(lon_pts.min()), float(lat_pts.min())
        maxx, maxy = float(lon_pts.max()), float(lat_pts.max())
    dx = (maxx - minx) * 0.02 + 1e-9
    dy = (maxy - miny) * 0.02 + 1e-9
    gx = np.linspace(minx - dx, maxx + dx, _GRID_N)
    gy = np.linspace(miny - dy, maxy + dy, _GRID_N)
    lon_c = 0.5 * (gx[:-1] + gx[1:])
    lat_c = 0.5 * (gy[:-1] + gy[1:])
    lo_grid, la_grid = np.meshgrid(lon_c, lat_c, indexing="xy")
    centers = np.column_stack([lo_grid.ravel(), la_grid.ravel()])
    try:
        zi = interp(centers[:, 0], centers[:, 1]).reshape(lo_grid.shape)
    except Exception as exc:
        logger.warning("LinearNDInterpolator evaluation failed: %s", exc)
        return None
    if clip_poly is not None:
        inside = contains_xy(clip_poly, centers[:, 0], centers[:, 1]).reshape(
            lo_grid.shape
        )
        zi = np.where(inside, zi, np.nan)
    return gx, gy, zi


def _render_heatmap(
    *,
    stage: int,
    model_name: str,
    aoi_id: str,
    aoi_df: pd.DataFrame,
    uc_layer: gpd.GeoDataFrame,
    za_layer: gpd.GeoDataFrame,
    clip_poly,
    out_path: Path,
) -> bool:
    lon_pts = aoi_df["lon"].to_numpy(dtype=float)
    lat_pts = aoi_df["lat"].to_numpy(dtype=float)
    scores = aoi_df["y_score"].to_numpy(dtype=float)
    bounds = clip_poly.bounds if clip_poly is not None else None
    grid = _heatmap_grid(lon_pts, lat_pts, scores, clip_poly, bounds=bounds)
    if grid is None:
        return False
    gx, gy, zi = grid
    if np.all(~np.isfinite(zi)):
        logger.warning(
            "Heatmap interpolation produced no finite cells for AOI %s.", aoi_id
        )
        return False

    norm = Normalize(vmin=0.0, vmax=1.0)
    with plt.rc_context(
        {
            "font.family": "serif",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, ax = plt.subplots(figsize=(8.5, 7.5))
        _plot_basemap(ax, uc_layer=uc_layer, za_layer=za_layer)
        ax.pcolormesh(
            gx,
            gy,
            np.ma.masked_invalid(zi),
            cmap="RdYlGn_r",
            norm=norm,
            shading="flat",
            alpha=0.9,
        )
        positives = aoi_df[aoi_df["label"] == 1]
        _fire_overlay(ax, positives)
        cbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap="RdYlGn_r"),
            ax=ax,
            fraction=0.04,
            pad=0.02,
        )
        cbar.set_label("Predicted P(fire)")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.set_title(f"Stage {stage} | {model_name} | {aoi_id}")
        if not positives.empty:
            ax.legend(loc="upper right")
        ax.set_aspect("equal", adjustable="datalim")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    logger.info("wrote %s", out_path)
    return True


def render_aoi_probability_map(
    *,
    stage: int,
    model_name: str,
    aoi_id: str,
    stage_df: pd.DataFrame,
    model,
    feature_cols: list[str],
    config_payload: dict,
    out_path: Path,
    point_out_path: Path,
) -> Path | None:
    """Write interpolated heatmap to ``out_path`` and scatter points to ``point_out_path``."""
    aoi_df = stage_df[stage_df["aoi_id"] == aoi_id].copy()
    if aoi_df.empty:
        logger.warning("AOI %s has no test points; skipping spatial plot.", aoi_id)
        return None

    y_score = model.predict_proba(aoi_df[feature_cols].to_numpy())[:, 1]
    aoi_df["y_score"] = y_score

    aoi_specs = aoi_specs_from_yaml(config_payload)
    root = _project_root()
    aois = load_aoi_layers(
        aoi_specs,
        cnuc_shp_path=root / CNUC_DEFAULT_SHP,
        raw_dir=root / "data" / "raw",
        target_crs="EPSG:4326",
    )
    uc_layer, za_layer = _uc_za_subset(aois, aoi_id=aoi_id)
    clip_poly = _clip_union(uc_layer, za_layer)

    _render_point_scatter(
        stage=stage,
        model_name=model_name,
        aoi_id=aoi_id,
        aoi_df=aoi_df,
        uc_layer=uc_layer,
        za_layer=za_layer,
        out_path=point_out_path,
    )

    ok = _render_heatmap(
        stage=stage,
        model_name=model_name,
        aoi_id=aoi_id,
        aoi_df=aoi_df,
        uc_layer=uc_layer,
        za_layer=za_layer,
        clip_poly=clip_poly,
        out_path=out_path,
    )
    if not ok:
        logger.warning(
            "Heatmap failed for AOI %s; copying point scatter to %s", aoi_id, out_path
        )
        shutil.copy2(point_out_path, out_path)

    return out_path


def render_cv_val_probability_map(
    *,
    stage: int,
    model_name: str,
    cv_df: pd.DataFrame,
    cerrado_geojson: Path,
    out_path: Path,
    point_out_path: Path,
    seed: int = 42,
    max_points: int = 12000,
) -> Path | None:
    """Scatter predicted probabilities for pooled CV validation rows over Cerrado-MG."""
    required = {"lat", "lon", "label", "y_score"}
    missing = required - set(cv_df.columns)
    if missing:
        logger.warning("CV validation frame missing columns %s; skip spatial.", missing)
        return None
    if cv_df.empty:
        logger.warning("Empty CV validation frame; skip spatial.")
        return None

    plot_df = cv_df.copy()
    if len(plot_df) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(plot_df), size=max_points, replace=False)
        plot_df = plot_df.iloc[idx]

    cerrado = None
    if cerrado_geojson.exists():
        cerrado = gpd.read_file(cerrado_geojson)
        if cerrado.crs is None:
            cerrado.set_crs("EPSG:4326", inplace=True)
        cerrado = cerrado.to_crs("EPSG:4326")

    norm = Normalize(vmin=0.0, vmax=1.0)
    with plt.rc_context(
        {
            "font.family": "serif",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        fig, ax = plt.subplots(figsize=(9.0, 8.0))
        if cerrado is not None and not cerrado.empty:
            cerrado.boundary.plot(ax=ax, color="#2ca25f", linewidth=0.9, alpha=0.85)
        ax.scatter(
            plot_df["lon"],
            plot_df["lat"],
            c=plot_df["y_score"],
            cmap="RdYlGn_r",
            norm=norm,
            s=6,
            alpha=0.45,
            linewidths=0,
            rasterized=True,
            label=f"CV val points (n={len(plot_df)})",
        )
        positives = plot_df[plot_df["label"] == 1]
        _fire_overlay(ax, positives)
        cbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap="RdYlGn_r"),
            ax=ax,
            fraction=0.04,
            pad=0.02,
        )
        cbar.set_label("Predicted P(fire)")
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        title = f"Stage {stage} | {model_name} | CV validation (pooled folds)"
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_aspect("equal", adjustable="datalim")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        point_out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(point_out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
    logger.info("wrote %s", out_path)
    return out_path
