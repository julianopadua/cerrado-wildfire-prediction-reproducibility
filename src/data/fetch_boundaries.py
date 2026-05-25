# src/data/fetch_boundaries.py
"""Fetch official IBGE boundaries via geobr and build the Cerrado-MG mask.

Pulls the polygon of a Brazilian state and the polygons of the country biomes
through the geobr Python client (which mirrors the official IBGE shapefiles),
intersects the chosen biome with the chosen state, reprojects to the configured
CRS, and writes the result as a GeoJSON file.

The intersected polygon is the spatial mask we use to scope every downstream
extraction (GEE zonal statistics, BDQueimadas spatial join, CNUC filtering)
to the portion of the state of Minas Gerais that lies inside the Cerrado biome.

Run via:
    make fetch-boundaries
or directly:
    python -m src.data.fetch_boundaries [--config config/config.yaml]
                                        [--state-code MG]
                                        [--biome-name Cerrado]
                                        [--target-crs EPSG:4674]
                                        [--output PATH]

The script is idempotent. By default it overwrites the output GeoJSON to keep
the artefact in sync with the most recent geobr release; pass --skip-existing
to short-circuit when the output already exists.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import yaml

from src.utils.logging import get_logger

logger = get_logger(__name__)


def project_root(markers: tuple[str, ...] = ("Makefile", "config/config.yaml")) -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if all((parent / m).exists() for m in markers):
            return parent
    return Path.cwd().resolve()


@dataclass(frozen=True)
class BoundariesConfig:
    state_code: str
    biome_name: str
    source_crs: str
    target_crs: str
    metric_crs: str
    output_geojson: Path
    output_states_geojson: Path
    output_dem: Path
    geobr_year_state: int
    geobr_year_biomes: int
    dem_collection: str
    dem_resolution_degrees: float
    palette: dict[str, Any]

    @classmethod
    def from_yaml(cls, config_path: Path, root: Path) -> "BoundariesConfig":
        with config_path.open("r", encoding="utf-8") as fh:
            payload = yaml.safe_load(fh) or {}
        section = payload.get("boundaries")
        if not section:
            raise KeyError(
                f"Missing 'boundaries' section in {config_path}. "
                f"Add it before running fetch_boundaries."
            )
        default_states = "data/processed/shapefiles/brazil_states.geojson"
        default_dem = "data/processed/elevation/cerrado_mg_dem.tif"
        return cls(
            state_code=str(section["state_code"]),
            biome_name=str(section["biome_name"]),
            source_crs=str(section.get("source_crs", "EPSG:4674")),
            target_crs=str(section.get("target_crs", "EPSG:4674")),
            metric_crs=str(section.get("metric_crs", "EPSG:5880")),
            output_geojson=root / Path(section["output_geojson"]),
            output_states_geojson=root
            / Path(section.get("output_states_geojson", default_states)),
            output_dem=root / Path(section.get("output_dem", default_dem)),
            geobr_year_state=int(section.get("geobr_year_state", 2020)),
            geobr_year_biomes=int(section.get("geobr_year_biomes", 2019)),
            dem_collection=str(section.get("dem_collection", "cop-dem-glo-30")),
            dem_resolution_degrees=float(section.get("dem_resolution_degrees", 0.005)),
            palette=dict(section.get("palette", {}) or {}),
        )


def load_state(state_code: str, year: int) -> gpd.GeoDataFrame:
    """Load a single Brazilian state polygon via geobr."""
    import geobr

    gdf = geobr.read_state(code_state=state_code, year=year)
    if gdf is None or gdf.empty:
        raise RuntimeError(
            f"geobr returned an empty state for code={state_code}, year={year}"
        )
    return gdf


def load_all_states(year: int) -> gpd.GeoDataFrame:
    """Load all 27 Brazilian federative units via geobr."""
    import geobr

    gdf = geobr.read_state(code_state="all", year=year)
    if gdf is None or gdf.empty:
        raise RuntimeError(f"geobr returned no states for year={year}")
    return gdf


def load_all_states_cached(year: int, cache_path: Path) -> gpd.GeoDataFrame:
    """Read all Brazilian states from disk if cached, otherwise fetch and cache.

    geobr reads the IBGE shapefile over HTTP each call (~30 s); caching the
    GeoJSON locally cuts subsequent runs to a sub-second read.
    """
    if cache_path.exists():
        return gpd.read_file(cache_path)
    states = load_all_states(year)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    states.to_file(cache_path, driver="GeoJSON")
    return states


def load_biomes(year: int) -> gpd.GeoDataFrame:
    """Load all Brazilian biome polygons via geobr."""
    import geobr

    gdf = geobr.read_biomes(year=year)
    if gdf is None or gdf.empty:
        raise RuntimeError(f"geobr returned no biomes for year={year}")
    return gdf


def filter_biome(biomes: gpd.GeoDataFrame, name: str) -> gpd.GeoDataFrame:
    """Filter the biomes layer to a single biome by case-insensitive name match.

    The geobr biomes layer exposes the biome name under a column whose label has
    varied across releases (`name_biome`, `bioma`). This helper picks whichever
    is present and matches case-insensitively, raising a clear error otherwise.
    """
    candidate_columns = [
        c for c in biomes.columns if c.lower() in {"name_biome", "bioma", "biome"}
    ]
    if not candidate_columns:
        raise KeyError(
            f"Could not find a biome name column in geobr output. "
            f"Columns present: {list(biomes.columns)}"
        )
    column = candidate_columns[0]
    mask = biomes[column].astype(str).str.lower() == name.lower()
    selected = biomes.loc[mask].copy()
    if selected.empty:
        available = sorted(biomes[column].astype(str).unique().tolist())
        raise ValueError(
            f"Biome '{name}' not found in column '{column}'. Available: {available}"
        )
    return selected


def intersect_state_biome(
    state: gpd.GeoDataFrame,
    biome: gpd.GeoDataFrame,
    target_crs: str,
) -> gpd.GeoDataFrame:
    """Intersect the state polygon with the biome polygon.

    Both inputs are reprojected to a common CRS before the overlay so that the
    result is geometrically valid even when the geobr layers ship in different
    CRSs. The output keeps the state attributes plus the biome name column.
    """
    state_proj = state.to_crs(target_crs)
    biome_proj = biome.to_crs(target_crs)
    intersection = gpd.overlay(
        state_proj, biome_proj, how="intersection", keep_geom_type=True
    )
    if intersection.empty:
        raise RuntimeError("State and biome do not intersect with the given inputs.")
    return intersection


def annotate_area(gdf: gpd.GeoDataFrame, metric_crs: str) -> gpd.GeoDataFrame:
    """Compute the polygon area in square kilometres using a metric CRS."""
    out = gdf.copy()
    out["area_km2"] = out.to_crs(metric_crs).area / 1_000_000.0
    return out


def write_geojson(gdf: gpd.GeoDataFrame, path: Path) -> Path:
    """Write the GeoDataFrame to GeoJSON, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(path, driver="GeoJSON")
    return path


def build_cerrado_state_mask(cfg: BoundariesConfig) -> gpd.GeoDataFrame:
    """End-to-end pipeline: fetch state, fetch biomes, intersect, annotate area."""
    state = load_state(cfg.state_code, cfg.geobr_year_state)
    biomes = load_biomes(cfg.geobr_year_biomes)
    biome = filter_biome(biomes, cfg.biome_name)
    intersection = intersect_state_biome(state, biome, cfg.target_crs)
    return annotate_area(intersection, cfg.metric_crs)


def run(cfg: BoundariesConfig, *, skip_existing: bool = False) -> Path:
    logger.info(
        f"[fetch-boundaries] state={cfg.state_code} (year={cfg.geobr_year_state}) "
        f"biome={cfg.biome_name} (year={cfg.geobr_year_biomes}) target_crs={cfg.target_crs}"
    )
    if (
        skip_existing
        and cfg.output_geojson.exists()
        and cfg.output_states_geojson.exists()
    ):
        logger.info(
            f"[fetch-boundaries] {cfg.output_geojson} and {cfg.output_states_geojson} exist - skipping"
        )
        return cfg.output_geojson

    mask = build_cerrado_state_mask(cfg)
    out = write_geojson(mask, cfg.output_geojson)
    total_km2 = (
        float(mask["area_km2"].sum()) if "area_km2" in mask.columns else float("nan")
    )
    logger.info(
        f"[fetch-boundaries] wrote {out} ({len(mask)} feature(s), {total_km2:,.0f} km2)"
    )

    if not cfg.output_states_geojson.exists():
        states = load_all_states(cfg.geobr_year_state)
        cfg.output_states_geojson.parent.mkdir(parents=True, exist_ok=True)
        states.to_file(cfg.output_states_geojson, driver="GeoJSON")
        logger.info(
            f"[fetch-boundaries] cached {len(states)} state polygons to {cfg.output_states_geojson}"
        )
    return out


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fetch IBGE boundaries via geobr and build a state-by-biome spatial mask."
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to the YAML config holding the 'boundaries' section. "
        "Defaults to <repo-root>/config/config.yaml.",
    )
    p.add_argument("--state-code", type=str, default=None, help="Override state_code.")
    p.add_argument("--biome-name", type=str, default=None, help="Override biome_name.")
    p.add_argument("--target-crs", type=str, default=None, help="Override target_crs.")
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override output_geojson (path is taken as-is if absolute, otherwise relative to repo root).",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do nothing if the output GeoJSON already exists.",
    )
    return p


def _resolve_config(args: argparse.Namespace, root: Path) -> BoundariesConfig:
    config_path = (
        args.config if args.config is not None else (root / "config" / "config.yaml")
    )
    cfg = BoundariesConfig.from_yaml(config_path, root)
    overrides: dict[str, Any] = {}
    if args.state_code is not None:
        overrides["state_code"] = args.state_code
    if args.biome_name is not None:
        overrides["biome_name"] = args.biome_name
    if args.target_crs is not None:
        overrides["target_crs"] = args.target_crs
    if args.output is not None:
        out = args.output if args.output.is_absolute() else (root / args.output)
        overrides["output_geojson"] = out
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
