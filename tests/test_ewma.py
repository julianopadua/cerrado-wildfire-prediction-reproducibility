# tests/test_ewma.py

import pandas as pd

from src.preprocessing.ewma import add_ewma_features


def test_ewma_uses_prior_history_when_current_day_is_excluded():
    history = pd.DataFrame(
        {
            "sample_id": [1, 1, 1],
            "lag_days": [1, 2, 3],
            "t2m_c": [30.0, 20.0, 10.0],
        }
    )
    out = add_ewma_features(
        history,
        columns=["t2m_c"],
        half_lives_days=[3],
    )
    assert list(out.columns) == ["sample_id", "t2m_c_ewma_3d"]
    assert out["t2m_c_ewma_3d"].notna().all()
