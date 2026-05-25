# tests/test_stage_features.py

import pandas as pd

from src.preprocessing.ablation_builder import (
    STAGE1_FEATURE_COLS,
    STAGE2_FEATURE_COLS,
    STAGE3_FEATURE_COLS,
    STAGE4_FEATURE_COLS,
    derive_stage1_features,
    stage_feature_cols,
)


def test_stage_columns_are_strictly_nested():
    assert set(STAGE1_FEATURE_COLS) < set(STAGE2_FEATURE_COLS)
    assert set(STAGE2_FEATURE_COLS) < set(STAGE3_FEATURE_COLS)
    assert set(STAGE3_FEATURE_COLS) < set(STAGE4_FEATURE_COLS)
    assert stage_feature_cols(4) == STAGE4_FEATURE_COLS


def test_stage1_derivation_on_synthetic_row():
    df = pd.DataFrame(
        {
            "date": ["2021-09-15"],
            "temperature_2m": [303.15],
            "dewpoint_temperature_2m": [293.15],
            "u_component_of_wind_10m": [3.0],
            "v_component_of_wind_10m": [4.0],
            "total_precipitation_sum": [0.002],
        }
    )
    out = derive_stage1_features(df)
    assert round(float(out["t2m_c"].iloc[0]), 3) == 30.0
    assert round(float(out["wind_speed_10m"].iloc[0]), 3) == 5.0
    assert round(float(out["precip_mm"].iloc[0]), 3) == 2.0
    assert set(STAGE1_FEATURE_COLS).issubset(out.columns)
