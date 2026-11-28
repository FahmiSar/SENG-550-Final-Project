import os
import numpy as np
import pandas as pd
from data_loader import data_loader_postgres
from models import LoadForecastingSuite

def detect_columns(df):
    time_col = "timestamp" if "timestamp" in df.columns else "date"
    if "load_kw" in df.columns:
        target_col = "load_kw"
    else:
        candidates = [c for c in df.columns if c != "load_share" and any(k in c for k in ("load", "consumption", "demand", "kw", "mw"))]
        target_col = candidates[0]
    return time_col, target_col

def engineer_features(df, time_col, target_col):
    data = df.copy()
    data[time_col] = pd.to_datetime(data[time_col])

    has_meters = "meter_id" in data.columns
    sort_cols = ["meter_id", time_col] if has_meters else [time_col]
    data = data.sort_values(sort_cols).reset_index(drop=True)

    hour = data[time_col].dt.hour
    dow = data[time_col].dt.dayofweek
    month = data[time_col].dt.month

    data["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    data["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    data["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    data["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    data["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    data["is_weekend"] = (dow >= 5).astype(int)

    if has_meters:
        grouped_target = data.groupby("meter_id")[target_col]
        data["load_lag_1"] = grouped_target.shift(1)
        data["load_lag_24"] = grouped_target.shift(24)
        data["load_lag_168"] = grouped_target.shift(168)

        data["load_roll_mean_24"] = (
            grouped_target.rolling(window=24)
            .mean()
            .groupby(level=0)
            .shift(1)
            .reset_index(level=0, drop=True)
        )
        data["load_roll_std_24"] = (
            grouped_target.rolling(window=24)
            .std()
            .groupby(level=0)
            .shift(1)
            .reset_index(level=0, drop=True)
        )
    else:
        data["load_lag_1"] = data[target_col].shift(1)
        data["load_lag_24"] = data[target_col].shift(24)
        data["load_lag_168"] = data[target_col].shift(168)

        shifted = data[target_col].shift(1)
        data["load_roll_mean_24"] = shifted.rolling(window=24).mean()
        data["load_roll_std_24"] = shifted.rolling(window=24).std()

    temp_cols = [c for c in data.columns if "temp" in c]
    if temp_cols:
        t_col = temp_cols[0]
        data["heating_degree_hours"] = np.maximum(0.0, 18.0 - data[t_col])
        data["cooling_degree_hours"] = np.maximum(0.0, data[t_col] - 22.0)

    cat_cols = data.select_dtypes(include=["object", "category"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in {time_col, "date", "meter_id"}]
    if cat_cols:
        data = pd.get_dummies(data, columns=cat_cols, drop_first=True, dtype=int) 

    data = data.dropna().reset_index(drop=True)
    data = data.sort_values(time_col).reset_index(drop=True)

    exclude_cols = {time_col, "date", "meter_id", target_col}
    other_load_cols = [c for c in data.columns if c not in exclude_cols
        and c != "load_share"
        and not c.startswith("load_")
        and any(k in c for k in ("load", "consumption", "demand", "kw", "mw"))
    ]
    exclude_cols.update(other_load_cols)
    feature_cols = [c for c in data.select_dtypes(include=[np.number]).columns if c not in exclude_cols]

    return data[feature_cols], data[target_col], data[time_col]


if __name__ == "__main__":
    df = data_loader_postgres()
    time_col, target_col = detect_columns(df)
    X, y, timestamps = engineer_features(
        df, time_col=time_col, target_col=target_col
    )

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    suite = LoadForecastingSuite(seed=42)
    print("\nModel Accuracy and Latency Test")
    results_df = suite.run_benchmarks(X_train, y_train, X_test, y_test)
    print(results_df.to_string(index=False))

    print("\nComp. Scalability Test")
    scale_df = suite.run_scaling_curve(X, y)
    print(scale_df.to_string(index=False))

    os.makedirs("ML/outputs", exist_ok=True)
    results_df.to_csv("ML/outputs/model_comparison.csv", index=False)
    scale_df.to_csv("ML/outputs/scalability_benchmark.csv", index=False)