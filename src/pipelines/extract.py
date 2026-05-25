# src/pipelines/extract.py
"""CLI entry point for GEE extraction."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.data import gee_extractor


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _target_overrides(config_path: Path, stage: int, target: str) -> list[str]:
    if target == "train":
        return []
    payload = _load_yaml(config_path)
    aoi = payload.get("aoi_test", {})
    samples_path = aoi.get("samples_path")
    output_path = aoi.get(f"stage{stage}_extracted_path")
    if not samples_path or not output_path:
        raise KeyError(f"aoi_test paths are not configured for stage {stage}")
    return ["--samples-path", samples_path, "--output-path", output_path]


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract stage covariates with GEE.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--target", choices=("train", "aoi_test"), default="train")
    parser.add_argument("--samples-path", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    forwarded = ["--config", str(args.config), "--stage", str(args.stage)]
    if args.samples_path is not None:
        forwarded.extend(["--samples-path", str(args.samples_path)])
    if args.output_path is not None:
        forwarded.extend(["--output-path", str(args.output_path)])
    if args.samples_path is None and args.output_path is None:
        forwarded.extend(_target_overrides(args.config, args.stage, args.target))
    return gee_extractor.main(forwarded)

if __name__ == "__main__":
    raise SystemExit(main())
