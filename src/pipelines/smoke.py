# src/pipelines/smoke.py
"""Tiny no-data checks for the public workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.preprocessing.ablation_builder import derive_stage1_features, stage_feature_cols
from src.preprocessing.ewma import add_ewma_features
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "Makefile").exists() and (parent / "config" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


def run(config_path: Path) -> int:
    root = _project_root()
    config_path = config_path if config_path.is_absolute() else root / config_path
    with config_path.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    if payload.get("project", {}).get("study_period", {}).get("start") != "2019-01-01":
        raise ValueError("unexpected study start in config")

    stage1 = derive_stage1_features(
        pd.DataFrame(
            {
                "date": ["2021-09-15"],
                "temperature_2m": [303.15],
                "dewpoint_temperature_2m": [293.15],
                "u_component_of_wind_10m": [3.0],
                "v_component_of_wind_10m": [4.0],
                "total_precipitation_sum": [0.002],
            }
        )
    )
    missing = set(stage_feature_cols(1)) - set(stage1.columns)
    if missing:
        raise AssertionError(f"stage 1 synthetic row missing columns: {sorted(missing)}")

    ewma = add_ewma_features(
        pd.DataFrame(
            {
                "sample_id": [1, 1, 1],
                "lag_days": [3, 2, 1],
                "t2m_c": [10.0, 20.0, 30.0],
            }
        ),
        columns=["t2m_c"],
        half_lives_days=[3],
    )
    if ewma.empty or "t2m_c_ewma_3d" not in ewma:
        raise AssertionError("EWMA smoke check failed")

    logger.info("smoke checks passed")
    return 0


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run no-data workflow smoke checks.")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    return run(args.config)


if __name__ == "__main__":
    raise SystemExit(main())

