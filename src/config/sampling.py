# src/config/sampling.py
"""Configuration helpers for Phase 1 sampling and refinement modules."""

from __future__ import annotations

import glob
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def project_root(markers: tuple[str, ...] = ("Makefile", "config/config.yaml")) -> Path:
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if all((parent / marker).exists() for marker in markers):
            return parent
    return Path.cwd().resolve()


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def normalize_token(value: Any) -> str:
    text = "" if value is None else str(value).strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.upper()


@dataclass(frozen=True)
class Phase1Config:
    root: Path
    config_path: Path
    study_start: str
    study_end: str
    csv_glob: str
    bioma_filter: str
    estado_filter: tuple[str, ...]
    satellite_filter: tuple[str, ...]
    mask_path: Path
    target_crs: str
    metric_crs: str
    positives_path: Path
    samples_path: Path
    samples_audit_report: Path
    ratio: int
    buffer_km: float
    rng_seed: int
    oversampling_factor: int
    max_iterations: int
    fires_audit_output: Path
    audit_sample_frac: float
    audit_max_sample_rows: int
    peak_memory_warn_mb: float
    min_positives_warn: int
    bytes_per_row_memory: int
    bytes_per_row_parquet: int
    bytes_per_kdtree_point: int
    golden_positives_path: Path
    intermediate_dir: Path
    step_audits_dir: Path
    step_audit_basename: str
    step_output_paths: dict[int, Path] = field(default_factory=dict)
    fire_season_months: tuple[int, ...] = ()
    cluster_distance_km: float = 3.0
    cluster_temporal_window_days: int = 3
    landcover_raster_path: Path = Path(
        "data/processed/landcover/cerrado_mg_mapbiomas.tif"
    )
    landcover_exclude_classes: tuple[int, ...] = (
        9,
        15,
        18,
        19,
        20,
        21,
        24,
        25,
        30,
        31,
        33,
        35,
        36,
        39,
        40,
        41,
        46,
        47,
        48,
        62,
    )
    landcover_gee_asset: str = (
        "projects/mapbiomas-public/assets/brazil/lulc/collection9/"
        "mapbiomas_collection90_integration_v1"
    )
    landcover_band_prefix: str = "classification_"
    landcover_visualization_band_years: tuple[int, ...] = (
        2019,
        2020,
        2021,
        2022,
        2023,
        2024,
        2025,
    )
    landcover_latest_band_year: int = 2023
    landcover_visualization_scale_m: int = 500
    landcover_gee_sample_chunk_size: int = 5000
    landcover_drive_folder: str = "gee_exports_pau_furado"
    gee_cloud_project: str = ""

    @classmethod
    def from_yaml(cls, config_path: Path | None = None) -> "Phase1Config":
        root = project_root()
        resolved_config = config_path or (root / "config" / "config.yaml")
        if not resolved_config.is_absolute():
            resolved_config = root / resolved_config
        with resolved_config.open("r", encoding="utf-8") as fh:
            payload = yaml.safe_load(fh) or {}

        project = payload.get("project", {})
        period = project.get("study_period", {})
        bdq = payload.get("bdqueimadas", {})
        boundaries = payload.get("boundaries", {})
        sampling = payload.get("sampling", {})
        audit_fires = payload.get("audit_fires", {})
        phase1 = payload.get("phase1", {})
        landcover = phase1.get("landcover", {})
        gee = payload.get("gee", {})

        seed = int(sampling.get("rng_seed", project.get("seed", 42)))

        intermediate_dir = resolve_path(
            root, phase1.get("intermediate_dir", "data/interim")
        )
        step_outputs_payload = phase1.get("step_outputs", {})
        default_step_outputs = {
            0: "positives_step0_raw.parquet",
            1: "positives_step1_cerrado_mg.parquet",
            2: "positives_step2_landcover.parquet",
            3: "positives_step3_merged.parquet",
            4: "positives_step4_in_season.parquet",
        }
        step_output_paths = {
            n: intermediate_dir
            / step_outputs_payload.get(f"step{n}", default_step_outputs[n])
            for n in range(5)
        }

        return cls(
            root=root,
            config_path=resolved_config,
            study_start=str(period["start"]),
            study_end=str(period["end"]),
            csv_glob=str(bdq["csv_glob"]),
            bioma_filter=str(bdq.get("bioma_filter", "Cerrado")),
            estado_filter=tuple(
                str(v) for v in bdq.get("estado_filter", ["MINAS GERAIS"])
            ),
            satellite_filter=tuple(str(v) for v in bdq.get("satellite_filter", [])),
            mask_path=resolve_path(root, boundaries["output_geojson"]),
            target_crs=str(boundaries.get("target_crs", "EPSG:4674")),
            metric_crs=str(boundaries.get("metric_crs", "EPSG:5880")),
            positives_path=resolve_path(
                root,
                sampling.get("positives_path", "data/interim/golden_positives.parquet"),
            ),
            samples_path=resolve_path(root, sampling["samples_path"]),
            samples_audit_report=resolve_path(root, sampling["audit_report"]),
            ratio=int(sampling.get("ratio", 10)),
            buffer_km=float(sampling.get("buffer_km", 5.0)),
            rng_seed=seed,
            oversampling_factor=int(sampling.get("oversampling_factor", 4)),
            max_iterations=int(sampling.get("max_iterations", 50)),
            fires_audit_output=resolve_path(
                root,
                audit_fires.get(
                    "output", "reports/audits/phase1_fires_intake_audit.json"
                ),
            ),
            audit_sample_frac=float(audit_fires.get("sample_frac", 0.05)),
            audit_max_sample_rows=int(audit_fires.get("max_sample_rows", 50_000)),
            peak_memory_warn_mb=float(audit_fires.get("peak_memory_warn_mb", 512)),
            min_positives_warn=int(audit_fires.get("min_positives_warn", 100)),
            bytes_per_row_memory=int(audit_fires.get("bytes_per_row_memory", 41)),
            bytes_per_row_parquet=int(audit_fires.get("bytes_per_row_parquet", 16)),
            bytes_per_kdtree_point=int(audit_fires.get("bytes_per_kdtree_point", 80)),
            golden_positives_path=resolve_path(
                root,
                phase1.get(
                    "golden_positives_path", "data/interim/golden_positives.parquet"
                ),
            ),
            intermediate_dir=intermediate_dir,
            step_audits_dir=resolve_path(
                root, phase1.get("step_audits_dir", "reports/audits")
            ),
            step_audit_basename=str(phase1.get("step_audit_basename", "positives")),
            step_output_paths=step_output_paths,
            fire_season_months=tuple(
                int(m) for m in phase1.get("fire_season_months", [5, 6, 7, 8, 9, 10])
            ),
            cluster_distance_km=float(phase1.get("cluster_distance_km", 3.0)),
            cluster_temporal_window_days=int(
                phase1.get("cluster_temporal_window_days", 3)
            ),
            landcover_raster_path=resolve_path(
                root,
                landcover.get(
                    "raster_path",
                    "data/processed/landcover/cerrado_mg_mapbiomas.tif",
                ),
            ),
            landcover_exclude_classes=tuple(
                int(c)
                for c in landcover.get(
                    "exclude_classes",
                    [
                        9,
                        15,
                        18,
                        19,
                        20,
                        21,
                        24,
                        25,
                        30,
                        31,
                        33,
                        35,
                        36,
                        39,
                        40,
                        41,
                        46,
                        47,
                        48,
                        62,
                    ],
                )
            ),
            landcover_gee_asset=str(
                landcover.get(
                    "gee_asset",
                    "projects/mapbiomas-public/assets/brazil/lulc/collection9/"
                    "mapbiomas_collection90_integration_v1",
                )
            ),
            landcover_band_prefix=str(landcover.get("band_prefix", "classification_")),
            landcover_visualization_band_years=tuple(
                int(y)
                for y in landcover.get(
                    "visualization_band_years",
                    [2019, 2020, 2021, 2022, 2023, 2024, 2025],
                )
            ),
            landcover_latest_band_year=int(landcover.get("latest_band_year", 2023)),
            landcover_visualization_scale_m=int(
                landcover.get("visualization_scale", 500)
            ),
            landcover_gee_sample_chunk_size=int(
                landcover.get("gee_sample_chunk_size", 5000)
            ),
            landcover_drive_folder=str(
                landcover.get("drive_folder", gee.get("drive_folder", "gee_exports"))
            ),
            gee_cloud_project=str(gee.get("cloud_project", "")),
        )

    def csv_paths(self) -> list[Path]:
        pattern = self.csv_glob
        search = (
            str(resolve_path(self.root, pattern))
            if not Path(pattern).is_absolute()
            else pattern
        )
        paths = [Path(path) for path in sorted(glob.glob(search))]
        if not paths:
            raise FileNotFoundError(f"No BDQueimadas CSV files matched {self.csv_glob}")
        return paths

    @property
    def normalized_bioma_filter(self) -> str:
        return normalize_token(self.bioma_filter)

    @property
    def normalized_estado_filter(self) -> set[str]:
        return {normalize_token(value) for value in self.estado_filter}

    @property
    def normalized_satellite_filter(self) -> set[str]:
        return {normalize_token(value) for value in self.satellite_filter}

    def landcover_raster_path_for_year(self, year: int) -> Path:
        """Return the cached MapBiomas visualization raster path for one year."""
        base = self.landcover_raster_path
        suffix = base.suffix or ".tif"
        return base.with_name(f"{base.stem}_{int(year)}{suffix}")

    def landcover_raster_paths_by_year(
        self, years: tuple[int, ...] | list[int] | None = None
    ) -> dict[int, Path]:
        selected_years = years or self.landcover_visualization_band_years
        return {
            int(year): self.landcover_raster_path_for_year(int(year))
            for year in selected_years
        }

    def step_output(self, step: int) -> Path:
        if step not in self.step_output_paths:
            raise KeyError(f"No configured output for step {step}")
        return self.step_output_paths[step]

    def step_audit_path(self, step: int, step_name: str) -> Path:
        return (
            self.step_audits_dir
            / f"{self.step_audit_basename}_step{step}_{step_name}.json"
        )


@dataclass(frozen=True)
class AOITestConfig:
    """Configuration for the dedicated AOI test set (decoupled from training).

    Phase 1b constraint 4 excludes the UC+ZA polygons from the training base;
    this config drives the inverse operation: sampling positives and absences
    *inside* the UC+ZA, with a heavily imbalanced operational ratio. The
    resulting point list is reused unchanged across stages so the per-stage
    PR-AUC delta isolates the marginal value of the variable family.
    """

    root: Path
    config_path: Path
    positives_source_path: Path
    aoi_positives_path: Path
    samples_path: Path
    audit_report: Path
    ratio: int
    buffer_km: float
    rng_seed: int
    oversampling_factor: int
    max_iterations: int
    fire_season_months: tuple[int, ...]
    target_crs: str
    metric_crs: str
    landcover_exclude_classes: tuple[int, ...]
    landcover_gee_asset: str
    landcover_band_prefix: str
    landcover_latest_band_year: int
    landcover_chunk_size: int
    gee_cloud_project: str
    stage1_extracted_path: Path
    stage1_processed_path: Path

    @classmethod
    def from_yaml(cls, config_path: Path | None = None) -> "AOITestConfig":
        root = project_root()
        resolved = config_path or (root / "config" / "config.yaml")
        if not resolved.is_absolute():
            resolved = root / resolved
        with resolved.open("r", encoding="utf-8") as fh:
            payload = yaml.safe_load(fh) or {}

        boundaries = payload.get("boundaries", {})
        phase1 = payload.get("phase1", {})
        landcover = phase1.get("landcover", {})
        gee = payload.get("gee", {})
        sampling = payload.get("sampling", {})
        aoi_test = payload.get("aoi_test", {})
        if not aoi_test:
            raise KeyError("config/config.yaml is missing the `aoi_test` block.")

        return cls(
            root=root,
            config_path=resolved,
            positives_source_path=resolve_path(
                root,
                sampling.get("positives_path", "data/interim/golden_positives.parquet"),
            ),
            aoi_positives_path=resolve_path(
                root,
                aoi_test.get(
                    "positives_path", "data/interim/aoi_test_positives.parquet"
                ),
            ),
            samples_path=resolve_path(
                root,
                aoi_test.get("samples_path", "data/interim/aoi_test_samples.parquet"),
            ),
            audit_report=resolve_path(
                root,
                aoi_test.get(
                    "audit_report", "reports/audits/aoi_test_samples_audit.json"
                ),
            ),
            ratio=int(aoi_test.get("ratio", 100)),
            buffer_km=float(aoi_test.get("buffer_km", 5.0)),
            rng_seed=int(aoi_test.get("rng_seed", 17)),
            oversampling_factor=int(aoi_test.get("oversampling_factor", 6)),
            max_iterations=int(aoi_test.get("max_iterations", 80)),
            fire_season_months=tuple(
                int(m) for m in phase1.get("fire_season_months", [5, 6, 7, 8, 9, 10])
            ),
            target_crs=str(boundaries.get("target_crs", "EPSG:4674")),
            metric_crs=str(boundaries.get("metric_crs", "EPSG:5880")),
            landcover_exclude_classes=tuple(
                int(c)
                for c in landcover.get(
                    "exclude_classes",
                    [
                        9,
                        15,
                        18,
                        19,
                        20,
                        21,
                        24,
                        25,
                        30,
                        31,
                        33,
                        35,
                        36,
                        39,
                        40,
                        41,
                        46,
                        47,
                        48,
                        62,
                    ],
                )
            ),
            landcover_gee_asset=str(
                landcover.get(
                    "gee_asset",
                    "projects/mapbiomas-public/assets/brazil/lulc/collection9/"
                    "mapbiomas_collection90_integration_v1",
                )
            ),
            landcover_band_prefix=str(landcover.get("band_prefix", "classification_")),
            landcover_latest_band_year=int(landcover.get("latest_band_year", 2023)),
            landcover_chunk_size=int(landcover.get("gee_sample_chunk_size", 5000)),
            gee_cloud_project=str(gee.get("cloud_project", "")),
            stage1_extracted_path=resolve_path(
                root,
                aoi_test.get(
                    "stage1_extracted_path",
                    "data/raw/gee/stage1_aoi_test/era5_land_samples.parquet",
                ),
            ),
            stage1_processed_path=resolve_path(
                root,
                aoi_test.get(
                    "stage1_processed_path",
                    "data/processed/stage1_aoi_test.parquet",
                ),
            ),
        )
