# src/data/aoi_loader.py
"""Load target Conservation Units (UCs) and their Zonas de Amortecimento (ZAs).

Reads UC polygons from the CNUC shapefile and matches each one to its ZA from
the IDE-Sisema datasets (plano de manejo, then 3 km radius). RPPNs are legally
exempt from ZAs and contribute UC-only geometry. Used by Phase 1b sampling
(spatial hold-out) and by stage evaluation (per-AOI test sets).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import geopandas as gpd
from shapely.geometry.base import BaseGeometry

from src.data.ide_sisema_loader import build_za_layer
from src.utils.logging import get_logger

logger = get_logger(__name__)

CNUC_DEFAULT_SHP = (
    "data/raw/cnuc/shapefiles/cnuc_2026_03_atualizado/" "cnuc_2026_03_atualizado.shp"
)
CNUC_ENCODING = "CP1252"


@dataclass(frozen=True)
class AOISpec:
    aoi_id: str
    cd_cnuc: str
    name: str
    za_expected: str
    uc_only_test: bool


@dataclass
class AOILayers:
    """Container for AOI geometries in a common CRS.

    `uc_layer`: UC polygon per AOI (`uc_id`, `aoi_id`, `uc_name`, `geometry`).
    `za_layer`: ZA polygon per AOI when present (RPPNs absent).
    `combined`: per-AOI union (UC + ZA) used for hold-out and test labeling.
    """

    uc_layer: gpd.GeoDataFrame
    za_layer: gpd.GeoDataFrame
    combined: gpd.GeoDataFrame
    crs: str

    def holdout_geometry(self) -> BaseGeometry:
        """Return the union of all AOI combined polygons (training hold-out)."""
        return self.combined.geometry.union_all()

    def aoi_geometry(self, aoi_id: str, *, polygon_only: bool = False) -> BaseGeometry:
        if polygon_only:
            row = self.uc_layer[self.uc_layer["aoi_id"] == aoi_id]
        else:
            row = self.combined[self.combined["aoi_id"] == aoi_id]
        if row.empty:
            raise KeyError(f"Unknown AOI id: {aoi_id}")
        return row.geometry.iloc[0]


def _load_cnuc_polygons(shp_path: Path, target_crs: str) -> gpd.GeoDataFrame:
    if not shp_path.exists():
        raise FileNotFoundError(
            f"CNUC shapefile not found: {shp_path}. Run `make ingest-cnuc`."
        )
    os.environ.setdefault("SHAPE_ENCODING", CNUC_ENCODING)
    gdf = gpd.read_file(shp_path, encoding=CNUC_ENCODING)
    keep = ["cd_cnuc", "nome_uc", "categoria", "grupo", "cerrado", "geometry"]
    keep = [c for c in keep if c in gdf.columns]
    return gdf[keep].to_crs(target_crs)


def _select_target_ucs(
    cnuc: gpd.GeoDataFrame, specs: Iterable[AOISpec]
) -> gpd.GeoDataFrame:
    rows: list[dict] = []
    for spec in specs:
        match = cnuc[cnuc["cd_cnuc"].astype(str) == spec.cd_cnuc]
        if match.empty:
            raise KeyError(
                f"AOI cd_cnuc={spec.cd_cnuc} ({spec.name}) not found in CNUC."
            )
        if len(match) > 1:
            logger.warning(
                "AOI cd_cnuc=%s has %d matches; taking the first.",
                spec.cd_cnuc,
                len(match),
            )
        row = match.iloc[0]
        rows.append(
            {
                "aoi_id": spec.aoi_id,
                "cd_cnuc": spec.cd_cnuc,
                "uc_name": str(row["nome_uc"]),
                "uc_only_test": spec.uc_only_test,
                "za_expected": spec.za_expected,
                "geometry": row.geometry,
            }
        )
    return gpd.GeoDataFrame(rows, crs=cnuc.crs)


def load_aoi_layers(
    aoi_specs: list[AOISpec],
    *,
    cnuc_shp_path: Path,
    raw_dir: Path,
    target_crs: str = "EPSG:4326",
) -> AOILayers:
    """Build UC, ZA, and combined geometries for the configured AOI list.

    Parameters
    ----------
    aoi_specs:
        Ordered list of `AOISpec` (one per target UC).
    cnuc_shp_path:
        Path to the CNUC polygon shapefile (CP1252-encoded).
    raw_dir:
        Directory containing the IDE-Sisema ZA zip files.
    target_crs:
        Output CRS for all geometries (default WGS84).
    """
    cnuc_4674 = _load_cnuc_polygons(cnuc_shp_path, target_crs="EPSG:4674")
    uc_layer = _select_target_ucs(cnuc_4674, aoi_specs).to_crs(target_crs)

    uc_for_za = uc_layer.rename(columns={"cd_cnuc": "uc_id"})[
        ["uc_id", "uc_name", "geometry"]
    ]
    za_layer_raw = build_za_layer(uc_for_za, raw_dir=raw_dir, target_crs=target_crs)
    aoi_lookup = uc_layer[["cd_cnuc", "aoi_id"]].rename(columns={"cd_cnuc": "uc_id"})
    za_layer = za_layer_raw.merge(aoi_lookup, on="uc_id", how="left")

    combined_rows: list[dict] = []
    for _, uc_row in uc_layer.iterrows():
        aoi_id = uc_row["aoi_id"]
        uc_geom = uc_row.geometry
        if uc_row["uc_only_test"]:
            combined_geom = uc_geom
            za_source_used = "none"
        else:
            za_match = za_layer[za_layer["aoi_id"] == aoi_id]
            if za_match.empty:
                logger.warning(
                    "AOI %s (%s) expected ZA but none matched IDE-Sisema; "
                    "falling back to UC-only test surface.",
                    aoi_id,
                    uc_row["uc_name"],
                )
                combined_geom = uc_geom
                za_source_used = "missing"
            else:
                combined_geom = uc_geom.union(za_match.geometry.iloc[0])
                za_source_used = str(za_match["za_source"].iloc[0])
        combined_rows.append(
            {
                "aoi_id": aoi_id,
                "uc_id": uc_row["cd_cnuc"],
                "uc_name": uc_row["uc_name"],
                "uc_only_test": uc_row["uc_only_test"],
                "za_source": za_source_used,
                "geometry": combined_geom,
            }
        )
    combined = gpd.GeoDataFrame(combined_rows, crs=target_crs)
    logger.info(
        "Loaded %d AOIs (with ZA: %d; UC-only: %d).",
        len(uc_layer),
        int((combined["za_source"].isin(["plano_de_manejo", "raio_3km"])).sum()),
        int((combined["za_source"].isin(["none", "missing"])).sum()),
    )
    return AOILayers(
        uc_layer=uc_layer, za_layer=za_layer, combined=combined, crs=target_crs
    )


def aoi_specs_from_yaml(payload: dict) -> list[AOISpec]:
    """Build AOI specs from the `aois.cnuc_codes` block of `config/config.yaml`."""
    raw = (payload.get("aois") or {}).get("cnuc_codes") or []
    if not raw:
        raise KeyError("config/config.yaml is missing aois.cnuc_codes")
    specs: list[AOISpec] = []
    for entry in raw:
        specs.append(
            AOISpec(
                aoi_id=str(entry["id"]),
                cd_cnuc=str(entry["cd_cnuc"]),
                name=str(entry["name"]),
                za_expected=str(entry.get("za_expected", "none")),
                uc_only_test=bool(entry.get("uc_only_test", False)),
            )
        )
    return specs
