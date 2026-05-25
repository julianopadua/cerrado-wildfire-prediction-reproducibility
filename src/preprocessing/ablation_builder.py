# src/preprocessing/ablation_builder.py
"""Build per-stage analysis-ready datasets from raw GEE samples + Phase 1.

Two parallel artifacts per stage:

  - Training set: built from the global 91k Phase 1 samples (which excluded the
    UC+ZA via constraint 4). Columns are strictly nested across stages.
    Output: `data/processed/stage{k}.parquet`. No AOI columns; the training
    base is geographically homogeneous by construction.

  - AOI test set: built from `data/interim/aoi_test_samples.parquet` (positives
    + 1:N absences sampled *inside* the UC+ZA by `src/data/sample_aoi_absences`).
    Output: `data/processed/stage{k}_aoi_test.parquet`. Carries an `aoi_id`
    column so per-UC metrics can be computed downstream.

The same (date, lat, lon) keys are used for the AOI test parquet across all
four stages; only feature columns differ. This guarantees per-stage PR-AUC
deltas isolate the marginal value of the variable family rather than
test-sample variability.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.preprocessing.ewma import add_ewma_features
from src.utils.logging import get_logger

logger = get_logger(__name__)


CNUC_DEFAULT_SHP = (
    "data/raw/cnuc/shapefiles/cnuc_2026_03_atualizado/" "cnuc_2026_03_atualizado.shp"
)

ERA5_BANDS = (
    "temperature_2m",
    "dewpoint_temperature_2m",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "total_precipitation_sum",
)

STAGE1_FEATURE_COLS = (
    "t2m_c",
    "rh2m",
    "wind_speed_10m",
    "wind_dir_sin",
    "wind_dir_cos",
    "precip_mm",
    "sin_doy",
    "cos_doy",
)

STAGE2_FEATURE_COLS = (
    *STAGE1_FEATURE_COLS,
    "ndvi",
    "ndwi",
    "lst",
)

STAGE3_FEATURE_COLS = (
    *STAGE2_FEATURE_COLS,
    "slope",
    "aspect",
    "distance_built_m",
)

DEFAULT_EWMA_SOURCE_COLS = (
    "t2m_c",
    "rh2m",
    "precip_mm",
    "ndvi",
    "ndwi",
    "lst",
)
DEFAULT_EWMA_HALF_LIVES_DAYS = (3, 7, 15)
EWMA_FEATURE_COLS = tuple(
    f"{col}_ewma_{half_life}d"
    for col in DEFAULT_EWMA_SOURCE_COLS
    for half_life in DEFAULT_EWMA_HALF_LIVES_DAYS
)

STAGE4_FEATURE_COLS = (
    *STAGE3_FEATURE_COLS,
    *EWMA_FEATURE_COLS,
)

FEATURE_COLS_BY_STAGE = {
    1: STAGE1_FEATURE_COLS,
    2: STAGE2_FEATURE_COLS,
    3: STAGE3_FEATURE_COLS,
    4: STAGE4_FEATURE_COLS,
}

SURFACE_FEATURE_COLS = ("ndvi", "ndwi", "lst")
TOPOGRAPHY_FEATURE_COLS = ("slope", "aspect", "distance_built_m")


def stage_feature_cols(stage: int) -> tuple[str, ...]:
    """Return the model feature columns for an implemented ablation stage."""
    try:
        return FEATURE_COLS_BY_STAGE[int(stage)]
    except KeyError as exc:
        raise ValueError(f"Stage {stage} feature columns are not implemented.") from exc


@dataclass(frozen=True)
class Stage1BuilderConfig:
    samples_path: Path
    era5_path: Path
    output_path: Path
    config_path: Path

    @classmethod
    def from_yaml(
        cls, root: Path, payload: dict, config_path: Path
    ) -> "Stage1BuilderConfig":
        sampling = payload.get("sampling", {})
        stage1 = payload.get("stage1", {})
        samples_path = root / sampling.get(
            "samples_path", "data/interim/spatiotemporal_samples.parquet"
        )
        era5_path = root / stage1.get(
            "output_path", "data/raw/gee/stage1/era5_land_samples.parquet"
        )
        output_path = root / stage1.get(
            "processed_path", "data/processed/stage1.parquet"
        )
        return cls(
            samples_path=samples_path,
            era5_path=era5_path,
            output_path=output_path,
            config_path=config_path,
        )


def _project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "Makefile").exists() and (parent / "config" / "config.yaml").exists():
            return parent
    return Path.cwd().resolve()


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _saturation_vapor_pressure_hpa(temp_c: np.ndarray) -> np.ndarray:
    """Magnus formula. Inputs in degrees Celsius; output in hPa."""
    return 6.112 * np.exp(17.67 * temp_c / (temp_c + 243.5))


def derive_stage1_features(merged: pd.DataFrame) -> pd.DataFrame:
    """Transform raw ERA5-Land bands into the Stage 1 feature set."""
    df = merged.copy()

    t2m_c = df["temperature_2m"].astype(float) - 273.15
    td_c = df["dewpoint_temperature_2m"].astype(float) - 273.15
    es_t = _saturation_vapor_pressure_hpa(t2m_c.to_numpy())
    es_td = _saturation_vapor_pressure_hpa(td_c.to_numpy())
    rh = 100.0 * es_td / es_t
    df["t2m_c"] = t2m_c
    df["rh2m"] = np.clip(rh, 0.0, 100.0)

    u10 = df["u_component_of_wind_10m"].astype(float).to_numpy()
    v10 = df["v_component_of_wind_10m"].astype(float).to_numpy()
    speed = np.sqrt(u10**2 + v10**2)
    safe = np.where(speed == 0, 1e-9, speed)
    df["wind_speed_10m"] = speed
    df["wind_dir_sin"] = u10 / safe
    df["wind_dir_cos"] = v10 / safe

    df["precip_mm"] = df["total_precipitation_sum"].astype(float) * 1000.0

    doy = pd.to_datetime(df["date"]).dt.dayofyear.astype(float).to_numpy()
    radians = 2.0 * np.pi * doy / 366.0
    df["sin_doy"] = np.sin(radians)
    df["cos_doy"] = np.cos(radians)
    return df


def _merge_and_derive_stage1(samples: pd.DataFrame, era5_path: Path) -> pd.DataFrame:
    """Shared body: merge ERA5 bands and derive Stage 1 features."""
    era5 = pd.read_parquet(era5_path)
    missing_bands = [b for b in ERA5_BANDS if b not in era5.columns]
    if missing_bands:
        raise KeyError(f"ERA5 parquet missing bands: {missing_bands}")
    era5 = era5[["sample_id", *ERA5_BANDS]]

    merged = samples.merge(era5, on="sample_id", how="left")
    null_band_rows = merged[list(ERA5_BANDS)].isna().any(axis=1).sum()
    if null_band_rows:
        logger.warning(
            "%d / %d samples have null ERA5 bands; dropping them.",
            int(null_band_rows),
            len(merged),
        )
        merged = merged.dropna(subset=list(ERA5_BANDS)).reset_index(drop=True)
    return derive_stage1_features(merged)


@dataclass(frozen=True)
class Stage2BuilderConfig:
    """Build settings for the Stage 2 training parquet."""

    stage1_processed_path: Path
    surface_path: Path
    output_path: Path

    @classmethod
    def from_yaml(cls, root: Path, payload: dict) -> "Stage2BuilderConfig":
        stage1 = payload.get("stage1", {})
        stage2 = payload.get("stage2", {})
        return cls(
            stage1_processed_path=root
            / stage1.get("processed_path", "data/processed/stage1.parquet"),
            surface_path=root
            / stage2.get("output_path", "data/raw/gee/stage2/surface_samples.parquet"),
            output_path=root
            / stage2.get("processed_path", "data/processed/stage2.parquet"),
        )


@dataclass(frozen=True)
class Stage2AOITestBuilderConfig:
    """Build settings for the Stage 2 dedicated AOI test parquet."""

    stage1_processed_path: Path
    surface_path: Path
    output_path: Path

    @classmethod
    def from_yaml(cls, root: Path, payload: dict) -> "Stage2AOITestBuilderConfig":
        aoi_test = payload.get("aoi_test", {})
        if not aoi_test:
            raise KeyError("config/config.yaml is missing the `aoi_test` block.")
        return cls(
            stage1_processed_path=root
            / aoi_test.get(
                "stage1_processed_path", "data/processed/stage1_aoi_test.parquet"
            ),
            surface_path=root
            / aoi_test.get(
                "stage2_extracted_path",
                "data/raw/gee/stage2_aoi_test/surface_samples.parquet",
            ),
            output_path=root
            / aoi_test.get(
                "stage2_processed_path", "data/processed/stage2_aoi_test.parquet"
            ),
        )


@dataclass(frozen=True)
class Stage3BuilderConfig:
    """Build settings for the Stage 3 training parquet."""

    stage2_processed_path: Path
    topography_path: Path
    output_path: Path

    @classmethod
    def from_yaml(cls, root: Path, payload: dict) -> "Stage3BuilderConfig":
        stage2 = payload.get("stage2", {})
        stage3 = payload.get("stage3", {})
        return cls(
            stage2_processed_path=root
            / stage2.get("processed_path", "data/processed/stage2.parquet"),
            topography_path=root
            / stage3.get(
                "output_path", "data/raw/gee/stage3/topography_samples.parquet"
            ),
            output_path=root
            / stage3.get("processed_path", "data/processed/stage3.parquet"),
        )


@dataclass(frozen=True)
class Stage3AOITestBuilderConfig:
    """Build settings for the Stage 3 dedicated AOI test parquet."""

    stage2_processed_path: Path
    topography_path: Path
    output_path: Path

    @classmethod
    def from_yaml(cls, root: Path, payload: dict) -> "Stage3AOITestBuilderConfig":
        aoi_test = payload.get("aoi_test", {})
        if not aoi_test:
            raise KeyError("config/config.yaml is missing the `aoi_test` block.")
        return cls(
            stage2_processed_path=root
            / aoi_test.get(
                "stage2_processed_path", "data/processed/stage2_aoi_test.parquet"
            ),
            topography_path=root
            / aoi_test.get(
                "stage3_extracted_path",
                "data/raw/gee/stage3_aoi_test/topography_samples.parquet",
            ),
            output_path=root
            / aoi_test.get(
                "stage3_processed_path", "data/processed/stage3_aoi_test.parquet"
            ),
        )


@dataclass(frozen=True)
class Stage4BuilderConfig:
    """Build settings for the Stage 4 training parquet."""

    stage3_processed_path: Path
    history_path: Path
    output_path: Path
    ewma_columns: tuple[str, ...]
    half_lives_days: tuple[int, ...]
    naming: str
    include_current_day: bool
    min_history_days: int

    @classmethod
    def from_yaml(cls, root: Path, payload: dict) -> "Stage4BuilderConfig":
        stage3 = payload.get("stage3", {})
        stage4 = payload.get("stage4", {})
        ewma = payload.get("ewma", {})
        return cls(
            stage3_processed_path=root
            / stage3.get("processed_path", "data/processed/stage3.parquet"),
            history_path=root
            / stage4.get(
                "history_output_path",
                "data/raw/gee/stage4/temporal_history.parquet",
            ),
            output_path=root
            / stage4.get("processed_path", "data/processed/stage4.parquet"),
            ewma_columns=tuple(ewma.get("apply_to", list(DEFAULT_EWMA_SOURCE_COLS))),
            half_lives_days=tuple(
                int(v)
                for v in ewma.get("half_lives_days", list(DEFAULT_EWMA_HALF_LIVES_DAYS))
            ),
            naming=str(ewma.get("naming", "{var}_ewma_{halflife}d")),
            include_current_day=bool(ewma.get("include_current_day", False)),
            min_history_days=int(ewma.get("min_history_days", 1)),
        )


@dataclass(frozen=True)
class Stage4AOITestBuilderConfig:
    """Build settings for the Stage 4 dedicated AOI test parquet."""

    stage3_processed_path: Path
    history_path: Path
    output_path: Path
    ewma_columns: tuple[str, ...]
    half_lives_days: tuple[int, ...]
    naming: str
    include_current_day: bool
    min_history_days: int

    @classmethod
    def from_yaml(cls, root: Path, payload: dict) -> "Stage4AOITestBuilderConfig":
        aoi_test = payload.get("aoi_test", {})
        ewma = payload.get("ewma", {})
        if not aoi_test:
            raise KeyError("config/config.yaml is missing the `aoi_test` block.")
        return cls(
            stage3_processed_path=root
            / aoi_test.get(
                "stage3_processed_path", "data/processed/stage3_aoi_test.parquet"
            ),
            history_path=root
            / aoi_test.get(
                "stage4_extracted_path",
                "data/raw/gee/stage4_aoi_test/temporal_history.parquet",
            ),
            output_path=root
            / aoi_test.get(
                "stage4_processed_path", "data/processed/stage4_aoi_test.parquet"
            ),
            ewma_columns=tuple(ewma.get("apply_to", list(DEFAULT_EWMA_SOURCE_COLS))),
            half_lives_days=tuple(
                int(v)
                for v in ewma.get("half_lives_days", list(DEFAULT_EWMA_HALF_LIVES_DAYS))
            ),
            naming=str(ewma.get("naming", "{var}_ewma_{halflife}d")),
            include_current_day=bool(ewma.get("include_current_day", False)),
            min_history_days=int(ewma.get("min_history_days", 1)),
        )


def derive_stage2_features(surface: pd.DataFrame) -> pd.DataFrame:
    """Validate and type Stage 2 surface features from extracted GEE samples."""
    missing = [col for col in SURFACE_FEATURE_COLS if col not in surface.columns]
    if missing:
        raise KeyError(f"Surface parquet missing Stage 2 features: {missing}")
    out = surface.copy()
    for col in SURFACE_FEATURE_COLS:
        out[col] = out[col].astype(float)
    return out


def derive_stage3_features(topography: pd.DataFrame) -> pd.DataFrame:
    """Validate and type Stage 3 static spatial features from GEE samples."""
    missing = [col for col in TOPOGRAPHY_FEATURE_COLS if col not in topography.columns]
    if missing:
        raise KeyError(f"Topography parquet missing Stage 3 features: {missing}")
    out = topography.copy()
    for col in TOPOGRAPHY_FEATURE_COLS:
        out[col] = out[col].astype(float)
    return out


def _merge_stage2_surface(stage1_df: pd.DataFrame, surface_path: Path) -> pd.DataFrame:
    """Add Stage 2 surface features without changing Stage 1 row identity."""
    if "sample_id" not in stage1_df.columns:
        raise KeyError("Stage 1 processed parquet must include `sample_id`.")
    surface = pd.read_parquet(surface_path)
    if "sample_id" not in surface.columns:
        raise KeyError("Stage 2 surface parquet must include `sample_id`.")
    surface = derive_stage2_features(surface)
    surface = surface[["sample_id", *SURFACE_FEATURE_COLS]].drop_duplicates(
        subset=["sample_id"], keep="last"
    )
    merged = stage1_df.merge(surface, on="sample_id", how="left", validate="one_to_one")
    missing_rows = merged[list(SURFACE_FEATURE_COLS)].isna().any(axis=1).sum()
    if missing_rows:
        raise ValueError(
            f"Stage 2 surface merge left {int(missing_rows)} rows with missing "
            "surface features. Re-run `make extract STAGE=2` or "
            "`make extract-test STAGE=2` for the matching target."
        )
    return merged


def _merge_stage3_topography(
    stage2_df: pd.DataFrame, topography_path: Path
) -> pd.DataFrame:
    """Add Stage 3 static spatial features without changing Stage 2 row identity."""
    if "sample_id" not in stage2_df.columns:
        raise KeyError("Stage 2 processed parquet must include `sample_id`.")
    topography = pd.read_parquet(topography_path)
    if "sample_id" not in topography.columns:
        raise KeyError("Stage 3 topography parquet must include `sample_id`.")
    topography = derive_stage3_features(topography)
    topography = topography[["sample_id", *TOPOGRAPHY_FEATURE_COLS]].drop_duplicates(
        subset=["sample_id"], keep="last"
    )
    merged = stage2_df.merge(
        topography, on="sample_id", how="left", validate="one_to_one"
    )
    missing_rows = merged[list(TOPOGRAPHY_FEATURE_COLS)].isna().any(axis=1).sum()
    if missing_rows:
        raise ValueError(
            f"Stage 3 topography merge left {int(missing_rows)} rows with missing "
            "static spatial features. Re-run `make extract STAGE=3` or "
            "`make extract-test STAGE=3` for the matching target."
        )
    return merged


def _ewma_feature_columns(
    columns: tuple[str, ...], half_lives_days: tuple[int, ...], naming: str
) -> tuple[str, ...]:
    return tuple(
        naming.format(var=col, halflife=int(half_life))
        for col in columns
        for half_life in half_lives_days
    )


def _validate_stage4_feature_contract(ewma_cols: tuple[str, ...]) -> None:
    """Keep Stage 4 config aligned with the static feature contract."""
    if ewma_cols != EWMA_FEATURE_COLS:
        raise ValueError(
            "Stage 4 EWMA config does not match the static ablation feature "
            "contract used by training and audits. Update STAGE4_FEATURE_COLS "
            "and docs if changing ewma.apply_to, ewma.half_lives_days, or ewma.naming."
        )


def _merge_stage4_ewma(
    stage3_df: pd.DataFrame,
    history_path: Path,
    *,
    ewma_columns: tuple[str, ...],
    half_lives_days: tuple[int, ...],
    naming: str,
    include_current_day: bool,
    min_history_days: int,
) -> pd.DataFrame:
    """Add causal EWMA history features without changing Stage 3 row identity."""
    if "sample_id" not in stage3_df.columns:
        raise KeyError("Stage 3 processed parquet must include `sample_id`.")
    history = pd.read_parquet(history_path)
    missing = [
        col for col in ("sample_id", "lag_days", *ewma_columns) if col not in history
    ]
    if missing:
        raise KeyError(f"Stage 4 history parquet missing columns: {missing}")

    work = history.copy()
    work["lag_days"] = pd.to_numeric(work["lag_days"], errors="coerce")
    if work["lag_days"].isna().any():
        raise ValueError("Stage 4 history contains non-numeric lag_days values.")
    if not include_current_day:
        current_day_rows = int((work["lag_days"] <= 0).sum())
        if current_day_rows:
            logger.info(
                "dropping %d Stage 4 history rows with lag_days <= 0 for causal EWMA",
                current_day_rows,
            )
        work = work[work["lag_days"] > 0].reset_index(drop=True)

    missing_by_source = {
        col: int(work[col].isna().sum()) for col in ewma_columns if col in work
    }
    complete_rows = int(work[list(ewma_columns)].notna().all(axis=1).sum())
    if any(missing_by_source.values()):
        reason_counts = {}
        if "stage4_missing_reason" in work:
            reason_counts = {
                str(key): int(value)
                for key, value in work["stage4_missing_reason"]
                .dropna()
                .value_counts()
                .to_dict()
                .items()
            }
        logger.warning(
            "Stage 4 EWMA history has sparse missing source observations; "
            "EWMA will ignore NaNs per variable (rows=%d; complete_rows=%d; "
            "missing_by_source=%s; reason_counts=%s)",
            len(work),
            complete_rows,
            missing_by_source,
            reason_counts,
        )
    else:
        logger.info(
            "Stage 4 EWMA history is complete for all configured sources "
            "(rows=%d)",
            len(work),
        )

    ewma = add_ewma_features(
        work,
        columns=ewma_columns,
        half_lives_days=half_lives_days,
        naming=naming,
        group_col="sample_id",
        lag_col="lag_days",
        min_history_days=min_history_days,
    )
    ewma_cols = _ewma_feature_columns(ewma_columns, half_lives_days, naming)
    _validate_stage4_feature_contract(ewma_cols)
    merged = stage3_df.merge(ewma, on="sample_id", how="left", validate="one_to_one")
    missing_rows = merged[list(ewma_cols)].isna().any(axis=1).sum()
    if missing_rows:
        missing_by_feature = {
            col: int(merged[col].isna().sum())
            for col in ewma_cols
            if int(merged[col].isna().sum())
        }
        missing_sample_ids = (
            merged.loc[merged[list(ewma_cols)].isna().any(axis=1), "sample_id"]
            .head(20)
            .astype(int)
            .tolist()
        )
        raise ValueError(
            f"Stage 4 EWMA merge left {int(missing_rows)} rows with missing temporal "
            f"memory features. missing_by_feature={missing_by_feature}; "
            f"example_sample_ids={missing_sample_ids}. Increase "
            "`ewma.lookback_days` or lower `ewma.min_history_days` only if this "
            "diagnostic shows too little valid causal history for the matching "
            "target."
        )
    return merged


def build_stage1(cfg: Stage1BuilderConfig) -> Path:
    """Assemble `data/processed/stage1.parquet` for the training base.

    The training base never carries AOI columns: Phase 1b constraint 4
    excludes the UC+ZA from the absence pool, so AOI assignment would be
    near-degenerate and is moved to the dedicated AOI test parquet.
    """
    if not cfg.samples_path.exists():
        raise FileNotFoundError(f"Missing samples parquet: {cfg.samples_path}")
    if not cfg.era5_path.exists():
        raise FileNotFoundError(f"Missing ERA5 parquet: {cfg.era5_path}")

    samples = pd.read_parquet(cfg.samples_path).reset_index(drop=True)
    samples["sample_id"] = np.arange(len(samples), dtype=np.int64)
    samples["date"] = pd.to_datetime(samples["date"]).dt.normalize()
    merged = _merge_and_derive_stage1(samples, cfg.era5_path)

    keep_cols = ["sample_id", "date", "lat", "lon", "label", *STAGE1_FEATURE_COLS]
    out = merged[keep_cols].copy()
    out["label"] = out["label"].astype("int8")

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cfg.output_path, index=False)
    logger.info(
        "wrote %s (rows=%d; positives=%d)",
        cfg.output_path,
        len(out),
        int((out["label"] == 1).sum()),
    )
    return cfg.output_path


def build_stage2(cfg: Stage2BuilderConfig) -> Path:
    """Assemble `data/processed/stage2.parquet` as a strict Stage 1 superset."""
    if not cfg.stage1_processed_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 1 parquet: {cfg.stage1_processed_path}. "
            "Run `make preprocess STAGE=1` first."
        )
    if not cfg.surface_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 2 surface parquet: {cfg.surface_path}. "
            "Run `make extract STAGE=2` first."
        )

    stage1_df = pd.read_parquet(cfg.stage1_processed_path)
    merged = _merge_stage2_surface(stage1_df, cfg.surface_path)
    keep_cols = ["sample_id", "date", "lat", "lon", "label", *STAGE2_FEATURE_COLS]
    out = merged[keep_cols].copy()
    out["label"] = out["label"].astype("int8")

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cfg.output_path, index=False)
    logger.info(
        "wrote %s (rows=%d; positives=%d)",
        cfg.output_path,
        len(out),
        int((out["label"] == 1).sum()),
    )
    return cfg.output_path


def build_stage3(cfg: Stage3BuilderConfig) -> Path:
    """Assemble `data/processed/stage3.parquet` as a strict Stage 2 superset."""
    if not cfg.stage2_processed_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 2 parquet: {cfg.stage2_processed_path}. "
            "Run `make preprocess STAGE=2` first."
        )
    if not cfg.topography_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 3 topography parquet: {cfg.topography_path}. "
            "Run `make extract STAGE=3` first."
        )

    stage2_df = pd.read_parquet(cfg.stage2_processed_path)
    merged = _merge_stage3_topography(stage2_df, cfg.topography_path)
    keep_cols = ["sample_id", "date", "lat", "lon", "label", *STAGE3_FEATURE_COLS]
    out = merged[keep_cols].copy()
    out["label"] = out["label"].astype("int8")

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cfg.output_path, index=False)
    logger.info(
        "wrote %s (rows=%d; positives=%d)",
        cfg.output_path,
        len(out),
        int((out["label"] == 1).sum()),
    )
    return cfg.output_path


def build_stage4(cfg: Stage4BuilderConfig) -> Path:
    """Assemble `data/processed/stage4.parquet` as a strict Stage 3 superset."""
    if not cfg.stage3_processed_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 3 parquet: {cfg.stage3_processed_path}. "
            "Run `make preprocess STAGE=3` first."
        )
    if not cfg.history_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 4 temporal history parquet: {cfg.history_path}. "
            "Run `make extract STAGE=4` first."
        )

    stage3_df = pd.read_parquet(cfg.stage3_processed_path)
    merged = _merge_stage4_ewma(
        stage3_df,
        cfg.history_path,
        ewma_columns=cfg.ewma_columns,
        half_lives_days=cfg.half_lives_days,
        naming=cfg.naming,
        include_current_day=cfg.include_current_day,
        min_history_days=cfg.min_history_days,
    )
    ewma_cols = _ewma_feature_columns(cfg.ewma_columns, cfg.half_lives_days, cfg.naming)
    keep_cols = [
        "sample_id",
        "date",
        "lat",
        "lon",
        "label",
        *STAGE3_FEATURE_COLS,
        *ewma_cols,
    ]
    out = merged[keep_cols].copy()
    out["label"] = out["label"].astype("int8")

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cfg.output_path, index=False)
    logger.info(
        "wrote %s (rows=%d; positives=%d; ewma_features=%d)",
        cfg.output_path,
        len(out),
        int((out["label"] == 1).sum()),
        len(ewma_cols),
    )
    return cfg.output_path


@dataclass(frozen=True)
class Stage1AOITestBuilderConfig:
    """Build settings for the dedicated AOI test parquet."""

    samples_path: Path
    era5_path: Path
    output_path: Path

    @classmethod
    def from_yaml(cls, root: Path, payload: dict) -> "Stage1AOITestBuilderConfig":
        aoi_test = payload.get("aoi_test", {})
        if not aoi_test:
            raise KeyError("config/config.yaml is missing the `aoi_test` block.")
        samples_path = root / aoi_test.get(
            "samples_path", "data/interim/aoi_test_samples.parquet"
        )
        era5_path = root / aoi_test.get(
            "stage1_extracted_path",
            "data/raw/gee/stage1_aoi_test/era5_land_samples.parquet",
        )
        output_path = root / aoi_test.get(
            "stage1_processed_path", "data/processed/stage1_aoi_test.parquet"
        )
        return cls(
            samples_path=samples_path, era5_path=era5_path, output_path=output_path
        )


def build_stage1_aoi_test(cfg: Stage1AOITestBuilderConfig) -> Path:
    """Assemble `data/processed/stage1_aoi_test.parquet` from the AOI sample list."""
    if not cfg.samples_path.exists():
        raise FileNotFoundError(
            f"Missing AOI samples parquet: {cfg.samples_path}. "
            "Run `make sample-aoi-test` first."
        )
    if not cfg.era5_path.exists():
        raise FileNotFoundError(
            f"Missing ERA5 parquet for AOI test set: {cfg.era5_path}. "
            "Run `make extract-test STAGE=1` first."
        )

    samples = pd.read_parquet(cfg.samples_path).reset_index(drop=True)
    samples["sample_id"] = np.arange(len(samples), dtype=np.int64)
    samples["date"] = pd.to_datetime(samples["date"]).dt.normalize()
    if "aoi_id" not in samples.columns:
        raise KeyError(
            "AOI samples parquet must carry an `aoi_id` column "
            "(emitted by src/data/sample_aoi_absences.py)."
        )

    merged = _merge_and_derive_stage1(samples, cfg.era5_path)
    keep_cols = [
        "sample_id",
        "date",
        "lat",
        "lon",
        "label",
        "aoi_id",
        *STAGE1_FEATURE_COLS,
    ]
    out = merged[keep_cols].copy()
    out["label"] = out["label"].astype("int8")
    out["aoi_id"] = out["aoi_id"].astype(str)

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cfg.output_path, index=False)

    counts = out.groupby(["aoi_id", "label"]).size().unstack(fill_value=0)
    logger.info(
        "wrote %s (rows=%d; per-AOI counts=%s)",
        cfg.output_path,
        len(out),
        counts.to_dict(orient="index"),
    )
    return cfg.output_path


def build_stage2_aoi_test(cfg: Stage2AOITestBuilderConfig) -> Path:
    """Assemble `data/processed/stage2_aoi_test.parquet` as a Stage 1 superset."""
    if not cfg.stage1_processed_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 1 AOI test parquet: {cfg.stage1_processed_path}. "
            "Run `make preprocess-test STAGE=1` first."
        )
    if not cfg.surface_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 2 AOI surface parquet: {cfg.surface_path}. "
            "Run `make extract-test STAGE=2` first."
        )

    stage1_df = pd.read_parquet(cfg.stage1_processed_path)
    if "aoi_id" not in stage1_df.columns:
        raise KeyError("Stage 1 AOI parquet must carry an `aoi_id` column.")
    merged = _merge_stage2_surface(stage1_df, cfg.surface_path)
    keep_cols = [
        "sample_id",
        "date",
        "lat",
        "lon",
        "label",
        "aoi_id",
        *STAGE2_FEATURE_COLS,
    ]
    out = merged[keep_cols].copy()
    out["label"] = out["label"].astype("int8")
    out["aoi_id"] = out["aoi_id"].astype(str)

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cfg.output_path, index=False)
    logger.info(
        "wrote %s (rows=%d; positives=%d)",
        cfg.output_path,
        len(out),
        int((out["label"] == 1).sum()),
    )
    return cfg.output_path


def build_stage3_aoi_test(cfg: Stage3AOITestBuilderConfig) -> Path:
    """Assemble `data/processed/stage3_aoi_test.parquet` as a Stage 2 superset."""
    if not cfg.stage2_processed_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 2 AOI test parquet: {cfg.stage2_processed_path}. "
            "Run `make preprocess-test STAGE=2` first."
        )
    if not cfg.topography_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 3 AOI topography parquet: {cfg.topography_path}. "
            "Run `make extract-test STAGE=3` first."
        )

    stage2_df = pd.read_parquet(cfg.stage2_processed_path)
    if "aoi_id" not in stage2_df.columns:
        raise KeyError("Stage 2 AOI parquet must carry an `aoi_id` column.")
    merged = _merge_stage3_topography(stage2_df, cfg.topography_path)
    keep_cols = [
        "sample_id",
        "date",
        "lat",
        "lon",
        "label",
        "aoi_id",
        *STAGE3_FEATURE_COLS,
    ]
    out = merged[keep_cols].copy()
    out["label"] = out["label"].astype("int8")
    out["aoi_id"] = out["aoi_id"].astype(str)

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cfg.output_path, index=False)
    logger.info(
        "wrote %s (rows=%d; positives=%d)",
        cfg.output_path,
        len(out),
        int((out["label"] == 1).sum()),
    )
    return cfg.output_path


def build_stage4_aoi_test(cfg: Stage4AOITestBuilderConfig) -> Path:
    """Assemble `data/processed/stage4_aoi_test.parquet` as a Stage 3 superset."""
    if not cfg.stage3_processed_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 3 AOI test parquet: {cfg.stage3_processed_path}. "
            "Run `make preprocess-test STAGE=3` first."
        )
    if not cfg.history_path.exists():
        raise FileNotFoundError(
            f"Missing Stage 4 AOI temporal history parquet: {cfg.history_path}. "
            "Run `make extract-test STAGE=4` first."
        )

    stage3_df = pd.read_parquet(cfg.stage3_processed_path)
    if "aoi_id" not in stage3_df.columns:
        raise KeyError("Stage 3 AOI parquet must carry an `aoi_id` column.")
    merged = _merge_stage4_ewma(
        stage3_df,
        cfg.history_path,
        ewma_columns=cfg.ewma_columns,
        half_lives_days=cfg.half_lives_days,
        naming=cfg.naming,
        include_current_day=cfg.include_current_day,
        min_history_days=cfg.min_history_days,
    )
    ewma_cols = _ewma_feature_columns(cfg.ewma_columns, cfg.half_lives_days, cfg.naming)
    keep_cols = [
        "sample_id",
        "date",
        "lat",
        "lon",
        "label",
        "aoi_id",
        *STAGE3_FEATURE_COLS,
        *ewma_cols,
    ]
    out = merged[keep_cols].copy()
    out["label"] = out["label"].astype("int8")
    out["aoi_id"] = out["aoi_id"].astype(str)

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cfg.output_path, index=False)
    logger.info(
        "wrote %s (rows=%d; positives=%d; ewma_features=%d)",
        cfg.output_path,
        len(out),
        int((out["label"] == 1).sum()),
        len(ewma_cols),
    )
    return cfg.output_path


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the processed Stage k dataset for modeling."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument(
        "--target",
        choices=("train", "aoi_test"),
        default="train",
        help="Build the global training parquet (default) or the AOI test parquet.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    root = _project_root()
    base_payload = _load_yaml(root / "config" / "config.yaml")
    stage_payload = _load_yaml(args.config)
    payload = {
        **base_payload,
        **{k: v for k, v in stage_payload.items() if k != "extends"},
    }
    if "stage1" in stage_payload:
        payload["stage1"] = {
            **(base_payload.get("stage1") or {}),
            **stage_payload["stage1"],
        }
    if "stage2" in stage_payload:
        payload["stage2"] = {
            **(base_payload.get("stage2") or {}),
            **stage_payload["stage2"],
        }
    if "stage3" in stage_payload:
        payload["stage3"] = {
            **(base_payload.get("stage3") or {}),
            **stage_payload["stage3"],
        }
    if "stage4" in stage_payload:
        payload["stage4"] = {
            **(base_payload.get("stage4") or {}),
            **stage_payload["stage4"],
        }
    if "ewma" in stage_payload:
        payload["ewma"] = {
            **(base_payload.get("ewma") or {}),
            **stage_payload["ewma"],
        }
    try:
        if args.stage == 1 and args.target == "train":
            cfg = Stage1BuilderConfig.from_yaml(
                root, payload, root / "config" / "config.yaml"
            )
            build_stage1(cfg)
        elif args.stage == 1 and args.target == "aoi_test":
            test_cfg = Stage1AOITestBuilderConfig.from_yaml(root, payload)
            build_stage1_aoi_test(test_cfg)
        elif args.stage == 2 and args.target == "train":
            build_stage2(Stage2BuilderConfig.from_yaml(root, payload))
        elif args.stage == 2 and args.target == "aoi_test":
            build_stage2_aoi_test(Stage2AOITestBuilderConfig.from_yaml(root, payload))
        elif args.stage == 3 and args.target == "train":
            build_stage3(Stage3BuilderConfig.from_yaml(root, payload))
        elif args.stage == 3 and args.target == "aoi_test":
            build_stage3_aoi_test(Stage3AOITestBuilderConfig.from_yaml(root, payload))
        elif args.stage == 4 and args.target == "train":
            build_stage4(Stage4BuilderConfig.from_yaml(root, payload))
        elif args.stage == 4 and args.target == "aoi_test":
            build_stage4_aoi_test(Stage4AOITestBuilderConfig.from_yaml(root, payload))
        else:
            logger.error("Stage %d builder is not wired in this release.", args.stage)
            return 2
    except Exception as exc:
        logger.exception("ablation_builder failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
