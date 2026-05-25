# src/pipelines/doctor.py
"""Lightweight environment and configuration checks."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

import yaml

from src.preprocessing.ablation_builder import stage_feature_cols
from src.utils.logging import get_logger

logger = get_logger(__name__)

REQUIRED_IMPORTS = (
    "geopandas",
    "joblib",
    "matplotlib",
    "numpy",
    "pandas",
    "pyarrow",
    "sklearn",
    "yaml",
)

REQUIRED_DIRS = (
    "data/raw",
    "data/interim",
    "data/processed",
    "reports/audits",
    "reports/evaluations",
    "reports/figures",
    "models/trained",
    "models/artifacts",
)


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "Makefile").exists() and (parent / "config" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def run(config_path: Path) -> int:
    root = _project_root()
    config_path = config_path if config_path.is_absolute() else root / config_path
    failures: list[str] = []
    warnings: list[str] = []

    if not config_path.exists():
        failures.append(f"missing config: {config_path}")
        payload: dict[str, Any] = {}
    else:
        payload = _load_config(config_path)

    for dotted in REQUIRED_IMPORTS:
        try:
            importlib.import_module(dotted)
        except Exception as exc:
            failures.append(f"cannot import {dotted}: {exc}")

    for rel in REQUIRED_DIRS:
        if not (root / rel).exists():
            failures.append(f"missing directory: {rel}")

    for block in ("project", "paths", "gee", "aois", "phase1", "sampling", "aoi_test"):
        if block not in payload:
            failures.append(f"missing config block: {block}")

    text = config_path.read_text(encoding="utf-8") if config_path.exists() else ""
    if "YOUR_GCP_PROJECT_ID" in text:
        warnings.append("GEE project and asset placeholders still need replacement.")

    try:
        for stage in (1, 2, 3, 4):
            if not stage_feature_cols(stage):
                failures.append(f"stage {stage} has no configured features")
    except Exception as exc:
        failures.append(f"stage feature check failed: {exc}")

    for item in warnings:
        logger.warning(item)
    if failures:
        for item in failures:
            logger.error(item)
        return 1

    logger.info("doctor passed with %d warning(s)", len(warnings))
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check local reproducibility setup.")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    return run(args.config)


if __name__ == "__main__":
    raise SystemExit(main())

