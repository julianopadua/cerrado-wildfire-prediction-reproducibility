# src/data/fetch_elevation.py
"""Download a Copernicus DEM mosaic clipped to an arbitrary polygon.

Queries the Microsoft Planetary Computer STAC API for the Copernicus GLO-30
Digital Elevation Model (cop-dem-glo-30) over the bounding box of the supplied
polygon, merges intersecting Cloud Optimized GeoTIFF tiles with rasterio at a
configurable resolution, masks pixels outside the polygon, and writes a single
compressed GeoTIFF in EPSG:4326.

The Copernicus DEM is freely redistributable under the Copernicus open licence
and requires no auth on Planetary Computer. Tiles are 1 deg x 1 deg COGs at
~30 m resolution; the Cerrado-within-MG mask intersects roughly 60 of them.

Run via:
    make fetch-elevation
or directly:
    python -m src.data.fetch_elevation [--config config/config.yaml]
                                       [--output PATH] [--skip-existing]

The output path defaults to the value of `boundaries.output_dem` in the config.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd

from src.data.fetch_boundaries import BoundariesConfig, project_root
from src.utils.logging import get_logger

PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
logger = get_logger(__name__)


def fetch_dem_for_geometry(
    geom: gpd.GeoDataFrame,
    out_path: Path,
    *,
    collection: str = "cop-dem-glo-30",
    resolution_degrees: float = 0.005,
    skip_existing: bool = False,
) -> Path:
    """Fetch a DEM mosaic clipped to the union of polygons in `geom`.

    The polygon CRS does not need to be EPSG:4326; the function reprojects
    internally. The output GeoTIFF inherits the DEM's native CRS (EPSG:4326).
    """
    if skip_existing and out_path.exists():
        logger.info(f"[fetch-elevation] {out_path} exists - skipping (--skip-existing)")
        return out_path

    import numpy as np
    import planetary_computer
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.merge import merge
    from pystac_client import Client

    geom_4326 = geom.to_crs("EPSG:4326")
    bounds: tuple[float, float, float, float] = tuple(geom_4326.total_bounds)
    logger.info(f"[fetch-elevation] bbox (lon/lat) {bounds}")

    catalog = Client.open(PC_STAC_URL, modifier=planetary_computer.sign_inplace)
    search = catalog.search(collections=[collection], bbox=bounds)
    items = list(search.items())
    if not items:
        raise RuntimeError(
            f"No items returned by Planetary Computer for collection '{collection}' "
            f"and bbox {bounds}."
        )
    logger.info(f"[fetch-elevation] {len(items)} DEM tile(s) intersecting bbox")

    signed_hrefs = [item.assets["data"].href for item in items]
    sources = [rasterio.open(href) for href in signed_hrefs]
    try:
        logger.info(
            "[fetch-elevation] mosaicing tiles at "
            f"{resolution_degrees:g} degree resolution ..."
        )
        mosaic, transform = merge(
            sources,
            bounds=bounds,
            res=(resolution_degrees, resolution_degrees),
            dtype="float32",
            nodata=np.nan,
        )
    finally:
        for src in sources:
            src.close()

    logger.info("[fetch-elevation] clipping mosaic to mask geometry ...")
    data = mosaic[0].astype("float32")
    mask = geometry_mask(
        [geom.__geo_interface__ for geom in geom_4326.geometry],
        transform=transform,
        invert=True,
        out_shape=data.shape,
        all_touched=True,
    )
    data[~mask] = np.nan

    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": data.shape[0],
        "width": data.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": transform,
        "compress": "DEFLATE",
        "nodata": np.nan,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data, 1)
    logger.info(f"[fetch-elevation] wrote {out_path} (shape {tuple(data.shape)})")
    return out_path


def run(cfg: BoundariesConfig, *, skip_existing: bool = False) -> Path:
    if not cfg.output_geojson.exists():
        raise FileNotFoundError(
            f"Cannot fetch DEM: mask {cfg.output_geojson} is missing. "
            f"Run `make fetch-boundaries` first."
        )
    mask = gpd.read_file(cfg.output_geojson)
    return fetch_dem_for_geometry(
        mask,
        cfg.output_dem,
        collection=cfg.dem_collection,
        resolution_degrees=cfg.dem_resolution_degrees,
        skip_existing=skip_existing,
    )


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fetch a Copernicus DEM mosaic clipped to the Cerrado-MG mask."
    )
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--resolution-degrees", type=float, default=None)
    p.add_argument("--skip-existing", action="store_true")
    return p


def _resolve_config(args: argparse.Namespace, root: Path) -> BoundariesConfig:
    config_path = (
        args.config if args.config is not None else (root / "config" / "config.yaml")
    )
    cfg = BoundariesConfig.from_yaml(config_path, root)
    overrides: dict[str, Any] = {}
    if args.output is not None:
        out = args.output if args.output.is_absolute() else (root / args.output)
        overrides["output_dem"] = out
    if args.resolution_degrees is not None:
        overrides["dem_resolution_degrees"] = args.resolution_degrees
    if overrides:
        cfg = BoundariesConfig(**{**cfg.__dict__, **overrides})
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    root = project_root()
    cfg = _resolve_config(args, root)
    try:
        run(cfg, skip_existing=args.skip_existing)
    except Exception as exc:
        logger.info(f"[fail] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
