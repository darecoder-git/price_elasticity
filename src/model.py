import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split

FEATURES = [
    "price",
    "promotion",
    "dayofweek",
    "lag_1",
    "lag_7",
    "rolling_7",
]


def prepare_features(df):
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "product_id", "price", "units_sold", "promotion"])

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["product_id"] = df["product_id"].astype(str)

    df = df.dropna(subset=["date", "product_id"]).sort_values(["product_id", "date"]).reset_index(drop=True)

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce")
    df["promotion"] = pd.to_numeric(df["promotion"], errors="coerce").fillna(0).astype(int)

    df["price"] = df.groupby("product_id")["price"].transform(lambda s: s.fillna(s.median())).fillna(0.0)
    df["units_sold"] = df["units_sold"].fillna(0.0)
    df["dayofweek"] = df["date"].dt.dayofweek.fillna(0).astype(int)

    df["lag_1"] = df.groupby("product_id")["units_sold"].shift(1).fillna(0.0)
    df["lag_7"] = df.groupby("product_id")["units_sold"].shift(7).fillna(0.0)
    df["rolling_7"] = (
        df.groupby("product_id")["units_sold"]
        .transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
        .fillna(0.0)
    )

    numeric_columns = ["price", "units_sold", "promotion", "dayofweek", "lag_1", "lag_7", "rolling_7"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0.0)

    return df


def train_demand_model(df):
    if df is None or df.empty:
        raise ValueError("No data available to train the demand model.")

    prepared_df = prepare_features(df)
    if len(prepared_df) < 20:
        raise ValueError("At least 20 historical rows are required to train the model.")

    X = prepared_df[FEATURES]
    y = prepared_df["units_sold"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, shuffle=False, test_size=0.2
    )

    model = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        random_state=42,
    )

    model.fit(X_train, y_train)
    return model
