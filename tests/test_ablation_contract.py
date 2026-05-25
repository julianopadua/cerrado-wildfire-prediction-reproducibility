# tests/test_ablation_contract.py

import pandas as pd

from src.auditing.ablation_audit import _identity


def test_key_frame_is_stable_for_matching_rows():
    df = pd.DataFrame(
        {
            "sample_id": [2, 1],
            "date": ["2021-01-02", "2021-01-01"],
            "lat": [-18.0, -19.0],
            "lon": [-45.0, -46.0],
            "label": [0, 1],
            "feature": [10, 20],
        }
    )
    keys = _identity(df)
    assert list(keys["sample_id"]) == [1, 2]
    assert list(keys["label"]) == [1, 0]
