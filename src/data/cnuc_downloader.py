# src/data/cnuc_downloader.py
"""CNUC dataset downloader for the MMA open-data portal.

Discovers CNUC resources via the CKAN package_show API, downloads the latest
metadata CSV and the latest open-URL polygon ZIP into data/raw/cnuc/, extracts
the shapefile bundle, and writes a manifest describing what was fetched.

Idempotent: existing files with non-zero size are skipped. Locally placed ZIPs
under data/raw/cnuc/shapefiles/ are preserved and become the selected vintage
when their filename sorts higher than the latest open-URL ZIP. This is how a
human-fetched archive (e.g. a SharePoint-hosted SHP) overrides automatic picks.

Run via:
    make ingest-cnuc
or directly:
    python -m src.data.cnuc_downloader [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from src.utils.logging import get_logger

CKAN_BASE = "https://dados.mma.gov.br"
CKAN_DATASET_ID = "44b6dc8a-dc82-4a84-8d95-1b0da7c85dac"
CKAN_API_URL = f"{CKAN_BASE}/api/3/action/package_show?id={CKAN_DATASET_ID}"
logger = get_logger(__name__)

CSV_NAME_RE = re.compile(r"cnuc.*\.csv$|cnuc_\d{4}_\d{2}", re.IGNORECASE)
SHP_NAME_RE = re.compile(r"shp.*cnuc|cnuc.*shp|poligono|polygon", re.IGNORECASE)
VINTAGE_RE = re.compile(r"(\d{4})[_-]?(\d{2})")

# Hosts whose URLs require auth and cannot be fetched by an unattended job.
EXCLUDED_HOSTS = ("sharepoint.com",)


def project_root(markers: tuple[str, ...] = ("Makefile", "config/config.yaml")) -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if all((parent / m).exists() for m in markers):
            return parent
    return Path.cwd().resolve()


def fetch_resources(api_url: str, timeout: int = 60) -> list[dict[str, Any]]:
    response = requests.get(api_url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not payload.get("success"):
        raise RuntimeError(f"CKAN API returned success=False for {api_url}")
    resources = payload["result"].get("resources", [])
    if not resources:
        raise RuntimeError("CKAN dataset has zero resources")

    out: list[dict[str, Any]] = []
    for r in resources:
        last_modified = r.get("last_modified") or r.get("created")
        try:
            date = (
                datetime.fromisoformat(last_modified.replace("Z", "+00:00"))
                if last_modified
                else None
            )
        except (ValueError, AttributeError):
            date = None
        out.append(
            {
                "id": r.get("id", ""),
                "name": (r.get("name") or "").strip(),
                "format": (r.get("format") or "").upper().strip(),
                "url": (r.get("url") or "").strip(),
                "effective_date": date,
                "size": r.get("size"),
            }
        )
    out.sort(
        key=lambda r: r["effective_date"] or datetime.min.replace(tzinfo=timezone.utc),
        reverse=True,
    )
    return out


def is_excluded_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host.endswith(h) for h in EXCLUDED_HOSTS)


def pick_csv(resources: list[dict[str, Any]]) -> dict[str, Any]:
    for r in resources:
        haystack = f"{r['name']} {r['url']}"
        if r["url"].lower().endswith(".csv") and CSV_NAME_RE.search(haystack):
            return r
    raise LookupError("No CSV resource matched the CNUC name pattern")


def pick_shp_zip(resources: list[dict[str, Any]]) -> dict[str, Any]:
    for r in resources:
        if not r["url"].lower().endswith(".zip"):
            continue
        if is_excluded_host(r["url"]):
            continue
        haystack = f"{r['name']} {r['url']}"
        if SHP_NAME_RE.search(haystack):
            return r
    raise LookupError(
        "No open-URL ZIP resource matched the CNUC shapefile name pattern"
    )


def filename_from_url(url: str, fallback: str) -> str:
    name = url.rstrip("/").split("/")[-1].split("?")[0]
    return name or fallback


def download(
    url: str, destination: Path, chunk_size: int = 1 << 16, timeout: int = 300
) -> bool:
    """Download `url` to `destination` if missing or empty. Returns True on fresh download."""
    if destination.exists() and destination.stat().st_size > 0:
        logger.info(
            f"[skip] {destination.name} already present ({destination.stat().st_size:,} bytes)"
        )
        return False

    logger.info(f"[get ] {url}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    fh.write(chunk)
    tmp.replace(destination)
    logger.info(f"[done] {destination} ({destination.stat().st_size:,} bytes)")
    return True


def vintage_key(name: str) -> tuple[int, int, str]:
    m = VINTAGE_RE.search(name)
    if not m:
        return (0, 0, name.lower())
    return (int(m.group(1)), int(m.group(2)), name.lower())


def pick_local_zip(shp_dir: Path) -> Path | None:
    candidates = sorted(
        shp_dir.glob("*.zip"), key=lambda p: vintage_key(p.name), reverse=True
    )
    return candidates[0] if candidates else None


def extract_zip(archive: Path, target_dir: Path) -> list[Path]:
    existing = list(target_dir.rglob("*.shp"))
    if existing:
        logger.info(
            f"[skip] {target_dir.name} already extracted ({len(existing)} .shp file(s))"
        )
        return existing
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(target_dir)
    shps = list(target_dir.rglob("*.shp"))
    logger.info(f"[done] extracted {len(shps)} .shp file(s) to {target_dir}")
    return shps


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def run(out_dir: Path, root: Path) -> dict[str, Any]:
    metadata_dir = out_dir / "metadata"
    shapefile_dir = out_dir / "shapefiles"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    shapefile_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[ckan] querying {CKAN_API_URL}")
    resources = fetch_resources(CKAN_API_URL)
    logger.info(f"[ckan] {len(resources)} resource(s) discovered")

    csv_pick = pick_csv(resources)
    logger.info(f"[csv ] selected: {csv_pick['name']} -> {csv_pick['url']}")
    csv_path = metadata_dir / filename_from_url(csv_pick["url"], "cnuc.csv")
    download(csv_pick["url"], csv_path)

    shp_pick: dict[str, Any] | None = None
    try:
        shp_pick = pick_shp_zip(resources)
        logger.info(f"[shp ] CKAN candidate: {shp_pick['name']} -> {shp_pick['url']}")
        shp_zip_path = shapefile_dir / filename_from_url(
            shp_pick["url"], "cnuc_shapefiles.zip"
        )
        download(shp_pick["url"], shp_zip_path)
    except LookupError as exc:
        logger.info(f"[shp ] no open-URL ZIP from CKAN ({exc})")

    selected_zip = pick_local_zip(shapefile_dir)
    if selected_zip is None:
        raise RuntimeError(
            f"No ZIP found in {shapefile_dir}. CKAN had no open URL and no local "
            f"archive was provided. Drop a CNUC ZIP there and re-run."
        )
    logger.info(f"[shp ] selected vintage: {selected_zip.name}")

    extract_dir = shapefile_dir / selected_zip.stem
    shp_paths = extract_zip(selected_zip, extract_dir)

    manifest = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "ckan_dataset_id": CKAN_DATASET_ID,
        "csv": {
            "ckan_resource_id": csv_pick["id"],
            "name": csv_pick["name"],
            "url": csv_pick["url"],
            "effective_date": (
                csv_pick["effective_date"].isoformat()
                if csv_pick["effective_date"]
                else None
            ),
            "path": _rel(csv_path, root),
        },
        "shapefile": {
            "selected_zip": _rel(selected_zip, root),
            "extract_dir": _rel(extract_dir, root),
            "shp_files": [_rel(p, root) for p in shp_paths],
            "ckan_candidate": (
                {
                    "ckan_resource_id": shp_pick["id"],
                    "name": shp_pick["name"],
                    "url": shp_pick["url"],
                    "effective_date": (
                        shp_pick["effective_date"].isoformat()
                        if shp_pick["effective_date"]
                        else None
                    ),
                }
                if shp_pick is not None
                else None
            ),
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    logger.info(f"[done] manifest written to {_rel(manifest_path, root)}")
    return manifest


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download CNUC tabular and spatial data from the MMA CKAN portal."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <project_root>/data/raw/cnuc.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    root = project_root()
    out_dir = args.out_dir or (root / "data" / "raw" / "cnuc")
    try:
        run(out_dir, root)
    except Exception as exc:
        logger.info(f"[fail] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
