"""Load IDE-Sisema spatial datasets: zonas de amortecimento (ZA)."""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path

import geopandas as gpd

from src.utils.logging import get_logger

logger = get_logger(__name__)

RAW_ZA_3KM = "ide_2011_mg_amortecimento_uc_raio_3km_pol.zip"
RAW_ZA_MANEJO = "ide_2011_mg_amortecimento_uc_plano_manejo_pol.zip"

_ENCODING = "CP1252"
_PARTICLES = frozenset({"de", "do", "da", "das", "dos", "e", "a", "o"})


def _normalize(text: object) -> str:
    if not isinstance(text, str):
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    no_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = no_accents.replace("-", " ").replace("'", " ")
    return " ".join(cleaned.split()).casefold()


def _key_words(name_norm: str) -> frozenset[str]:
    return frozenset(w for w in name_norm.split() if w not in _PARTICLES)


def _names_match(a: str, b: str) -> bool:
    """Return True if two normalised UC names refer to the same unit.

    Ignores prepositions and articles so that slight naming differences between
    CNUC ("Serra do Cabral") and IDE-Sisema ("Serra do Cabral" without "da")
    do not break matching.
    """
    return a == b or _key_words(a) == _key_words(b)


def load_za_plano_manejo(
    raw_dir: Path, target_crs: str = "EPSG:4326"
) -> gpd.GeoDataFrame:
    """Load ZA formally defined in plano de manejo from IDE-Sisema."""
    path = Path(raw_dir) / RAW_ZA_MANEJO
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Download from IDE-Sisema.")
    os.environ.setdefault("SHAPE_ENCODING", _ENCODING)
    gdf = gpd.read_file(f"zip://{path}")
    return gdf.to_crs(target_crs)


def load_za_3km(raw_dir: Path, target_crs: str = "EPSG:4326") -> gpd.GeoDataFrame:
    """Load ZA defined by 3km radius (Decreto Estadual nº 47.941/2020) from IDE-Sisema."""
    path = Path(raw_dir) / RAW_ZA_3KM
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Download from IDE-Sisema.")
    os.environ.setdefault("SHAPE_ENCODING", _ENCODING)
    gdf = gpd.read_file(f"zip://{path}")
    return gdf.to_crs(target_crs)


def build_za_layer(
    uc_layer: gpd.GeoDataFrame,
    raw_dir: Path,
    target_crs: str = "EPSG:4326",
) -> gpd.GeoDataFrame:
    """Build a ZA GeoDataFrame matched to uc_layer by name.

    Returns columns: uc_id, uc_name, za_source, geometry.
    UCs without ZA (e.g. RPPNs) are silently excluded — RPPNs are
    legally exempt from ZA requirements (Lei nº 9.985/2000).

    Matching strategy: normalise names (strip accents, remove hyphens,
    casefold), then compare keyword sets ignoring prepositions. This handles
    naming inconsistencies between CNUC and IDE-Sisema datasets (e.g.
    "da Serra do Cabral" vs "Serra do Cabral").

    Parameters
    ----------
    uc_layer:
        GeoDataFrame with at least columns ``uc_id`` and ``uc_name``
        (as produced by the CNUC loader).
    raw_dir:
        Directory containing the IDE-Sisema zip files.
    target_crs:
        Output CRS for all geometries.
    """
    raw_dir = Path(raw_dir)
    za_manejo = load_za_plano_manejo(raw_dir, target_crs)
    za_3km = load_za_3km(raw_dir, target_crs)

    za_manejo["_norm"] = za_manejo["un_conserv"].map(_normalize)
    za_3km["_norm"] = za_3km["nome_uc"].map(_normalize)

    rows: list[dict] = []
    for _, uc_row in uc_layer.iterrows():
        uc_id = uc_row["uc_id"]
        uc_name = uc_row["uc_name"]
        uc_norm = _normalize(uc_name)

        match_m = za_manejo[
            za_manejo["_norm"].apply(lambda n: _names_match(uc_norm, n))
        ]
        if len(match_m):
            rows.append(
                {
                    "uc_id": uc_id,
                    "uc_name": uc_name,
                    "za_source": "plano_de_manejo",
                    "geometry": match_m.geometry.union_all(),
                }
            )
            logger.info(
                "ZA plano_de_manejo matched: uc_id=%s uc_name=%s", uc_id, uc_name
            )
            continue

        match_3 = za_3km[za_3km["_norm"].apply(lambda n: _names_match(uc_norm, n))]
        if len(match_3):
            rows.append(
                {
                    "uc_id": uc_id,
                    "uc_name": uc_name,
                    "za_source": "raio_3km",
                    "geometry": match_3.geometry.union_all(),
                }
            )
            logger.info("ZA raio_3km matched: uc_id=%s uc_name=%s", uc_id, uc_name)
            continue

        logger.info(
            "No ZA found for uc_id=%s uc_name=%s (RPPN or not in IDE-Sisema datasets)",
            uc_id,
            uc_name,
        )

    if not rows:
        return gpd.GeoDataFrame(
            columns=["uc_id", "uc_name", "za_source", "geometry"], crs=target_crs
        )
    return gpd.GeoDataFrame(rows, crs=target_crs)
