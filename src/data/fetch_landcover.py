# src/data/fetch_landcover.py
"""Cache MapBiomas Collection 9 land-cover rasters clipped to Cerrado-MG.

This file produces one GeoTIFF per visualization year for diagnostic maps. It is
**not** used for filtering: step 2 of `src.data.refine_positives` performs a
dynamic per-point GEE query at the fire's exact year (`classification_{year}`)
to avoid temporal leakage from land-use change.

Source: MapBiomas Collection 9 (Brazilian Annual Land Use and Land Cover),
GEE asset
`projects/mapbiomas-public/assets/brazil/lulc/collection9/mapbiomas_collection90_integration_v1`.
The asset stores one band per year (`classification_1985` ... `classification_2023`).
We download each visualization year up to `phase1.landcover.latest_band_year`
from GEE as its own GeoTIFF. Years after that (for example 2024 and 2025 when
latest is 2023) are filled by copying the latest year's file so EDA panels can
still facet by calendar year while showing the most recent MapBiomas mask.

Authentication uses `ee.Initialize(project=<gee.cloud_project>)`. Inline
download uses `ee.Image.getDownloadURL`. Drive exports are intentionally not
used, so `make fetch-landcover` remains a local, frictionless workflow.

Run via:
    make fetch-landcover
or directly:
    python -m src.data.fetch_landcover [--config config/config.yaml]
                                       [--output PATH] [--scale-m 250]
                                       [--skip-existing]
"""

from __future__ import annotations

import argparse
import io
import shutil
import zipfile
from pathlib import Path

import geopandas as gpd

from src.config.sampling import Phase1Config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _initialize_ee(cloud_project: str):
    import ee

    if cloud_project:
        ee.Initialize(project=cloud_project)
    else:
        ee.Initialize()
    return ee


def _mask_geometry(
    mask_path: Path,
) -> tuple[gpd.GeoDataFrame, tuple[float, float, float, float]]:
    if not mask_path.exists():
        raise FileNotFoundError(
            f"Mask not found: {mask_path}. Run `make fetch-boundaries` first."
        )
    mask = gpd.read_file(mask_path).to_crs("EPSG:4326")
    bounds = tuple(mask.total_bounds)
    return mask, bounds


def _band_name(cfg: Phase1Config, year: int) -> str:
    return f"{cfg.landcover_band_prefix}{int(year)}"


def _download_inline(
    image,
    region,
    *,
    band_name: str,
    scale_m: int,
    out_path: Path,
) -> Path:
    url = image.getDownloadURL(
        {
            "scale": scale_m,
            "region": region,
            "format": "GEO_TIFF",
            "crs": "EPSG:4326",
        }
    )
    logger.info("downloading MapBiomas band %s via getDownloadURL", band_name)
    import requests

    response = requests.get(url, timeout=600)
    response.raise_for_status()
    payload = response.content
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            tif_names = [name for name in zf.namelist() if name.endswith(".tif")]
            if not tif_names:
                raise RuntimeError("MapBiomas download zip contained no .tif file.")
            with zf.open(tif_names[0]) as src, out_path.open("wb") as dst:
                dst.write(src.read())
    else:
        out_path.write_bytes(payload)
    logger.info("wrote %s (%.2f MB)", out_path, out_path.stat().st_size / (1024 * 1024))
    return out_path


def fetch_landcover(cfg: Phase1Config, *, skip_existing: bool = False) -> list[Path]:
    mask, bounds = _mask_geometry(cfg.mask_path)
    scale_m = cfg.landcover_visualization_scale_m
    years = list(cfg.landcover_visualization_band_years)
    logger.info(
        "Cerrado-MG bbox (lon/lat) %s; asset=%s years=%s scale=%dm",
        bounds,
        cfg.landcover_gee_asset,
        years,
        scale_m,
    )

    ee_module = _initialize_ee(cfg.gee_cloud_project)
    region_geom = ee_module.Geometry.Rectangle(list(bounds))

    latest = int(cfg.landcover_latest_band_year)
    paths: list[Path] = []
    for year in years:
        y = int(year)
        out_path = cfg.landcover_raster_path_for_year(y)
        if skip_existing and out_path.exists():
            logger.info("%s exists - skipping year %s", out_path, y)
            paths.append(out_path)
            continue

        if y <= latest:
            band_name = _band_name(cfg, y)
            image = (
                ee_module.Image(cfg.landcover_gee_asset)
                .select(band_name)
                .clip(region_geom)
            )
            paths.append(
                _download_inline(
                    image,
                    region_geom,
                    band_name=band_name,
                    scale_m=scale_m,
                    out_path=out_path,
                )
            )
            continue

        source = cfg.landcover_raster_path_for_year(latest)
        if not source.exists():
            raise FileNotFoundError(
                f"Cannot build year {y} raster from latest band: missing {source}. "
                "Download years through latest_band_year first."
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out_path)
        logger.info(
            "copied MapBiomas latest-band raster %s -> %s (calendar year %s)",
            source,
            out_path,
            y,
        )
        paths.append(out_path)

    return paths


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cache one MapBiomas Collection 9 raster per visualization year "
            "clipped to Cerrado-MG."
        )
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--scale-m", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    try:
        cfg = Phase1Config.from_yaml(args.config)
        if args.output is not None:
            target = (
                args.output if args.output.is_absolute() else cfg.root / args.output
            )
            cfg = type(cfg)(**{**cfg.__dict__, "landcover_raster_path": target})
        if args.scale_m is not None:
            cfg = type(cfg)(
                **{**cfg.__dict__, "landcover_visualization_scale_m": args.scale_m}
            )
        fetch_landcover(cfg, skip_existing=args.skip_existing)
    except Exception as exc:
        logger.exception("fetch_landcover failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
