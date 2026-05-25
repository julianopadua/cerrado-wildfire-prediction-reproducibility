# tests/test_smoke_cli.py

import importlib
from pathlib import Path


def test_core_modules_import_without_data_files():
    modules = [
        "src.data.bdqueimadas_downloader",
        "src.data.cnuc_downloader",
        "src.data.fetch_boundaries",
        "src.data.gee_extractor",
        "src.preprocessing.ablation_builder",
        "src.models.logistic",
        "src.models.random_forest",
        "src.models.xgboost_model",
        "src.evaluation.metrics",
        "src.pipelines.extract",
        "src.pipelines.preprocess",
    ]
    for module in modules:
        importlib.import_module(module)


def test_public_makefile_exists():
    assert Path("Makefile").exists()
