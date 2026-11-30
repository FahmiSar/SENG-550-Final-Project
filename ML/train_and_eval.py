import os
import numpy as np
import pandas as pd
from data_loader import data_loader_postgres
from models import LoadForecastingSuite

def engineer_features(df):
    """
    Processes input data frame to include additional features that improve model performance. 
    
    Args:
        df (pd.DataFrame): Raw data presented as a pandas data frame.

    Returns:
        tuple[pd.DataFrame, pd.Series, pd.Series]: Processed data frame with added features.
    
    """
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    sort_cols = ["meter_id", "timestamp"]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    hour = df["timestamp"].dt.hour
    dow = df["timestamp"].dt.dayofweek
    month = df["timestamp"].dt.month

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    df["is_weekend"] = (dow >= 5).astype(int)

    grouped_target = df.groupby("meter_id")["load_kw"]
    df["load_lag_1"] = grouped_target.shift(1)
    df["load_lag_24"] = grouped_target.shift(24)
    df["load_lag_168"] = grouped_target.shift(168)

    df["load_roll_mean_24"] = (
        grouped_target.rolling(window=24)
        .mean()
        .groupby(level=0)
        .shift(1)
        .reset_index(level=0, drop=True)
    )
    df["load_roll_std_24"] = (
        grouped_target.rolling(window=24)
        .std()
        .groupby(level=0)
        .shift(1)
        .reset_index(level=0, drop=True)
    )

    temp_cols = [c for c in df.columns if "temp" in c]
    t_col = temp_cols[0]
    df["heating_degree_hours"] = np.maximum(0.0, 18.0 - df[t_col])
    df["cooling_degree_hours"] = np.maximum(0.0, df[t_col] - 22.0)

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c != "meter_id"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int) 

    df = df.dropna().reset_index(drop=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    exclude_cols = ["timestamp", "date", "meter_id", "load_kw"]
    feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]

    return df[feature_cols], df["load_kw"], df["timestamp"]


if __name__ == "__main__":
    df = data_loader_postgres()
    X, y, timestamps = engineer_features(df)

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    suite = LoadForecastingSuite()
    print("\nModel Accuracy and Latency Test")
    results_df = suite.run_benchmarks(X_train, y_train, X_test, y_test)
    print(results_df.to_string(index=False))

    print("\nComp. Scalability Test")
    scale_df = suite.run_scaling_curve(X, y)
    print(scale_df.to_string(index=False))

    os.makedirs("ML/outputs", exist_ok=True)
    results_df.to_csv("ML/outputs/model_comparison.csv", index=False)
    scale_df.to_csv("ML/outputs/scalability_benchmark.csv", index=False)