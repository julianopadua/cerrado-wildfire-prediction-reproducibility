# tests/test_config.py

from pathlib import Path

import yaml


def test_public_config_has_required_blocks():
    config_path = Path("config/config.yaml")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for key in [
        "project",
        "paths",
        "gee",
        "aois",
        "phase1",
        "sampling",
        "aoi_test",
        "modeling",
        "stage1",
        "stage2",
        "stage3",
        "stage4",
        "ewma",
    ]:
        assert key in payload


def test_config_uses_public_placeholders_not_private_project_ids():
    text = Path("config/config.yaml").read_text(encoding="utf-8")
    assert "YOUR_GCP_PROJECT_ID" in text
    assert "Projects/research" not in text
