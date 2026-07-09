import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import prepare_features


def test_prepare_features_fills_initial_lag_values_without_dropping_rows():
    df = pd.DataFrame(
        [
            {"date": "2024-01-01", "product_id": 1, "price": 10.0, "units_sold": 100, "promotion": 0},
            {"date": "2024-01-02", "product_id": 1, "price": 10.5, "units_sold": 95, "promotion": 1},
            {"date": "2024-01-01", "product_id": 2, "price": 12.0, "units_sold": 80, "promotion": 0},
        ]
    )

    prepared = prepare_features(df)

    assert not prepared.empty
    assert prepared["lag_1"].isna().sum() == 0
    assert prepared["lag_7"].isna().sum() == 0
    assert prepared["rolling_7"].isna().sum() == 0
    assert {"dayofweek", "lag_1", "lag_7", "rolling_7"}.issubset(prepared.columns)
