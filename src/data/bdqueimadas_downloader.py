# src/data/bdqueimadas_downloader.py
"""BDQueimadas annual fire-spot downloader.

Scrapes the INPE Queimadas dataserver index for the Brazilian reference
satellite product, downloads each yearly ZIP, and extracts its CSV into
data/raw/bdqueimadas/csv/.

The reference-satellite product (Brasil_sat_ref) reports one row per fire
detection by the official satellite of reference (currently AQUA_M-T after the
program's harmonisation), so daily counts are directly comparable across years
and form the ground-truth label source for the wildfire-prediction pipeline.

Run:
    make ingest-bdq
or:
    python -m src.data.bdqueimadas_downloader [--years 2019-2024] [--out-dir DIR]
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

import requests

from src.utils.logging import get_logger

INDEX_URL = "https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/Brasil_sat_ref/"
HREF_RE = re.compile(r'href="(focos_br_ref_(\d{4})\.zip)"')
logger = get_logger(__name__)


def project_root(markers: tuple[str, ...] = ("Makefile", "config/config.yaml")) -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if all((parent / m).exists() for m in markers):
            return parent
    return Path.cwd().resolve()


def discover(index_url: str = INDEX_URL, timeout: int = 60) -> list[dict[str, Any]]:
    response = requests.get(index_url, timeout=timeout)
    response.raise_for_status()
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for filename, year in HREF_RE.findall(response.text):
        if filename in seen:
            continue
        seen.add(filename)
        items.append(
            {
                "year": int(year),
                "filename": filename,
                "url": index_url + filename,
            }
        )
    items.sort(key=lambda d: d["year"])
    if not items:
        raise RuntimeError(f"No yearly ZIPs discovered at {index_url}")
    return items


def parse_year_filter(spec: str | None) -> set[int] | None:
    if not spec:
        return None
    if "-" in spec:
        a, b = spec.split("-", 1)
        return set(range(int(a), int(b) + 1))
    return {int(p) for p in spec.split(",")}


def download(
    url: str, destination: Path, chunk_size: int = 1 << 16, timeout: int = 600
) -> bool:
    if destination.exists() and destination.stat().st_size > 0:
        logger.info(
            f"[skip] {destination.name} present ({destination.stat().st_size:,} bytes)"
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
    logger.info(f"[done] {destination.name} ({destination.stat().st_size:,} bytes)")
    return True


def extract(archive: Path, csv_dir: Path) -> list[Path]:
    extracted: list[Path] = []
    with zipfile.ZipFile(archive, "r") as zf:
        for member in zf.namelist():
            if not member.lower().endswith(".csv"):
                continue
            target = csv_dir / Path(member).name
            if target.exists() and target.stat().st_size > 0:
                logger.info(f"[skip] {target.name} extracted")
                extracted.append(target)
                continue
            csv_dir.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
            logger.info(f"[done] extracted {target.name}")
            extracted.append(target)
    return extracted


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def run(out_dir: Path, root: Path, years: set[int] | None = None) -> dict[str, Any]:
    zips_dir = out_dir / "zips"
    csv_dir = out_dir / "csv"
    zips_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[scan] {INDEX_URL}")
    items = discover()
    if years:
        items = [i for i in items if i["year"] in years]
        if not items:
            raise RuntimeError(f"No yearly ZIPs match years filter {sorted(years)}")
    logger.info(f"[scan] {len(items)} year(s) selected: {[i['year'] for i in items]}")

    files: list[dict[str, Any]] = []
    for item in items:
        zip_path = zips_dir / item["filename"]
        download(item["url"], zip_path)
        csvs = extract(zip_path, csv_dir)
        for csv in csvs:
            files.append(
                {
                    "year": item["year"],
                    "zip": _rel(zip_path, root),
                    "csv": _rel(csv, root),
                    "csv_size_bytes": csv.stat().st_size,
                }
            )

    manifest = {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "source_url": INDEX_URL,
        "years": sorted({f["year"] for f in files}),
        "files": files,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    logger.info(f"[done] manifest written to {_rel(manifest_path, root)}")
    return manifest


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Download BDQueimadas yearly fire-spot CSVs from INPE Queimadas."
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output dir. Defaults to <project_root>/data/raw/bdqueimadas.",
    )
    p.add_argument(
        "--years",
        type=str,
        default=None,
        help="Year filter: 'YYYY', 'YYYY-YYYY', or comma list. Default: all available.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    root = project_root()
    out_dir = args.out_dir or (root / "data" / "raw" / "bdqueimadas")
    years = parse_year_filter(args.years)
    try:
        run(out_dir, root, years=years)
    except Exception as exc:
        logger.info(f"[fail] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
