"""
03_feature_engineering.py

Builds time-series features for modeling on top of the cleaned dataset.

Features created:
    - Calendar: hour, day_of_week, month, is_weekend
    - Lag variables: CO/NOx/NO2/C6H6/O3-proxy at 1h, 2h, 3h ago; T and RH at 1h, 3h ago
    - Rolling stats: 3h, 6h, 24h rolling mean and std for CO, NOx, NO2

Usage:
    python 03_feature_engineering.py
"""

import pandas as pd
from pathlib import Path

CLEAN_PATH = Path("air_quality_clean.csv")
FEATURED_PATH = Path("air_quality_features.csv")

LAG_POLLUTANTS = ["CO(GT)", "NOx(GT)", "NO2(GT)", "C6H6(GT)", "PT08.S5(O3)"]
LAG_HOURS = [1, 2, 3]

WEATHER_LAG_COLS = ["T", "RH"]
WEATHER_LAG_HOURS = [1, 3]

ROLLING_COLS = ["CO(GT)", "NOx(GT)", "NO2(GT)"]
ROLLING_WINDOWS = [3, 6, 24]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek  # 0=Monday
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in LAG_POLLUTANTS:
        for h in LAG_HOURS:
            df[f"{col}_lag{h}h"] = df[col].shift(h)

    for col in WEATHER_LAG_COLS:
        for h in WEATHER_LAG_HOURS:
            df[f"{col}_lag{h}h"] = df[col].shift(h)

    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    for col in ROLLING_COLS:
        for w in ROLLING_WINDOWS:
            # shift(1) first so the rolling window doesn't leak the current
            # (to-be-predicted) hour's value into its own feature
            shifted = df[col].shift(1)
            df[f"{col}_roll_mean_{w}h"] = shifted.rolling(window=w, min_periods=1).mean()
            df[f"{col}_roll_std_{w}h"] = shifted.rolling(window=w, min_periods=1).std()
    return df


def add_prediction_target(df: pd.DataFrame) -> pd.DataFrame:
    # Target: CO(GT) one hour ahead
    df["CO_target_next_hour"] = df["CO(GT)"].shift(-1)
    return df


def main():
    df = pd.read_csv(CLEAN_PATH, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_prediction_target(df)

    before = len(df)
    # Lag/rolling/target creation introduces NaNs at the start and end of
    # the series (no history yet, or no future value yet) - drop those rows
    df = df.dropna().reset_index(drop=True)
    print(f"Dropped {before - len(df)} rows with incomplete lag/target windows")

    df.to_csv(FEATURED_PATH, index=False)
    print(f"Saved feature-engineered dataset to {FEATURED_PATH}: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\nColumns:\n{df.columns.tolist()}")


if __name__ == "__main__":
    main()
