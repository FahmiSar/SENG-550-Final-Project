import io
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2

ETL_DIR = Path(__file__).resolve().parent
CSV_PATH = ETL_DIR.parent / "ML" / "smartgrid_5yr_hourly_natural-selected.csv"
SQL_DIR = ETL_DIR.parent / "SQL"
OUTPUT_DIR = ETL_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DB_CONFIG = {
    "dbname": os.environ.get("PGDATABASE", "smart_grid_db"),
    "user": os.environ.get("PGUSER", os.environ.get("USER", "postgres")),
    "password": os.environ.get("PGPASSWORD", ""),
    "host": os.environ.get("PGHOST", "localhost"),
    "port": os.environ.get("PGPORT", "5432"),
}


def extract_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    raw_rows = len(df)
    nulls = int(df.isna().sum().sum())
    dups = int(df.duplicated().sum())
    neg_loads = int((df["load_kw"] < 0).sum())

    # Clean & Transform
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    df["date"] = df["timestamp"].dt.date

    expected_hours = int((df["timestamp"].max() - df["timestamp"].min()).total_seconds() // 3600) + 1
    missing_hours = expected_hours - len(df)

    # Drop zero-variance column
    dropped_cols = []
    if "is_lockdown" in df.columns and df["is_lockdown"].nunique() <= 1:
        df = df.drop(columns=["is_lockdown"])
        dropped_cols.append("is_lockdown")

    # Collapse one-hot season columns
    df["season"] = "harmattan"
    df.loc[df["season_dry"] == 1, "season"] = "dry"
    df.loc[df["season_rainy"] == 1, "season"] = "rainy"
    df = df.drop(columns=["season_dry", "season_rainy", "season_harmattan"])

    # Collapse holiday flags into 'national' / 'religious' / None (NULL in Postgres)
    df["holiday_type"] = None
    df.loc[df["holiday_type_national"] == 1, "holiday_type"] = "national"
    df.loc[df["holiday_type_religious"] == 1, "holiday_type"] = "religious"
    df = df.drop(columns=["holiday_type_national", "holiday_type_religious"])

    # Convert flags to booleans to match schema.sql
    df["is_weekend"] = df["is_weekend"].astype(bool)
    df["is_rain_day"] = df["is_rain_day"].astype(bool)

    report = pd.DataFrame([
        {"metric": "raw_rows", "value": raw_rows},
        {"metric": "clean_rows", "value": len(df)},
        {"metric": "null_values", "value": nulls},
        {"metric": "duplicate_rows", "value": dups},
        {"metric": "negative_load_values", "value": neg_loads},
        {"metric": "missing_hourly_timestamps", "value": missing_hours},
        {"metric": "dropped_columns", "value": ",".join(dropped_cols) or "none"},
    ])
    report.to_csv(OUTPUT_DIR / "data_quality_report.csv", index=False)
    print(report.to_string(index=False))
    print()

    return df


def build_dim_date(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df[["date", "weekday", "is_weekend", "month", "season", "is_rain_day", "holiday_type"]]
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )


def build_dim_time(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df[["timestamp", "hour", "temperature"]]
        .drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def build_dim_meter(n_meters: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    types = (
        ["residential"] * int(n_meters * 0.60)
        + ["commercial"] * int(n_meters * 0.25)
        + ["industrial"] * (n_meters - int(n_meters * 0.60) - int(n_meters * 0.25))
    )
    base_weights = {"residential": 1.0, "commercial": 3.5, "industrial": 8.0}
    raw_weights = np.array([base_weights[t] * rng.uniform(0.8, 1.2) for t in types])
    shares = raw_weights / raw_weights.sum()

    return pd.DataFrame({
        "meter_id": [f"MTR_{i:04d}" for i in range(1, n_meters + 1)],
        "consumer_type": types,
        "load_share": np.round(shares, 6),
    })


def create_schema(conn):
    with conn.cursor() as cur:
        cur.execute((SQL_DIR / "schema.sql").read_text())
    conn.commit()


def create_views(conn):
    with conn.cursor() as cur:
        cur.execute((SQL_DIR / "denormalize.sql").read_text())
    conn.commit()


def copy_df(conn, df: pd.DataFrame, table_name: str):
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False)
    buf.seek(0)
    with conn.cursor() as cur:
        cur.copy_expert(f"COPY {table_name} FROM STDIN WITH (FORMAT CSV)", buf)
    conn.commit()


def main():
    clean_df = extract_and_clean(CSV_PATH)
    dim_date = build_dim_date(clean_df)
    dim_time = build_dim_time(clean_df)
    dim_meter = build_dim_meter(100)

    conn = psycopg2.connect(**DB_CONFIG)

    # 1. Create schema from SQL/schema.sql and load dimension tables
    create_schema(conn)
    copy_df(conn, dim_date, "dim_date")
    copy_df(conn, dim_time, "dim_time")
    copy_df(conn, dim_meter, "dim_meter")
    print(f"Loaded dim_date ({len(dim_date):,} rows), dim_time ({len(dim_time):,} rows), dim_meter ({len(dim_meter):,} rows)")

    # 2. Stream-load fact_load (1 meter at a time) via COPY
    rng = np.random.default_rng(42)
    total_rows = 0
    t0 = time.perf_counter()

    for _, meter in dim_meter.iterrows():
        noise = rng.normal(1.0, 0.05, size=len(clean_df))
        meter_load = np.clip(clean_df["load_kw"].values * meter["load_share"] * noise, 0.0, None)
        batch_df = pd.DataFrame({
            "meter_id": meter["meter_id"],
            "timestamp": clean_df["timestamp"].values,
            "date": clean_df["date"].values,
            "load_kw": np.round(meter_load, 4),
        })
        copy_df(conn, batch_df, "fact_load")
        total_rows += len(batch_df)

    elapsed = time.perf_counter() - t0
    print(f"Loaded fact_load ({total_rows:,} rows) in {elapsed:.2f}s ({total_rows / elapsed:,.0f} rows/sec)")

    # 3. Build the denormalised views for the ML data loader
    create_views(conn)
    print("Built v_load_denorm and mv_load_denorm")
    conn.close()


if __name__ == "__main__":
    main()