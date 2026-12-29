"""Loading and cleaning the monthly trip files."""

from pathlib import Path

import pandas as pd

from taxi_duration import config

PICKUP, DROPOFF = "lpep_pickup_datetime", "lpep_dropoff_datetime"


def month_path(month: str, data_dir: Path | None = None) -> Path:
    """Return the file for a month such as "2026-03" (parquet preferred over CSV)."""
    data_dir = Path(data_dir or config.DATA_DIR)
    for suffix in (".parquet", ".csv"):
        path = data_dir / f"green_tripdata_{month}{suffix}"
        if path.is_file():
            return path
    raise FileNotFoundError(f"No green_tripdata_{month}.parquet or .csv in {data_dir}")


def read_raw(path: Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, low_memory=False)
    df[PICKUP] = pd.to_datetime(df[PICKUP])
    df[DROPOFF] = pd.to_datetime(df[DROPOFF])
    return df


def clean(df: pd.DataFrame, month: str | None = None) -> pd.DataFrame:
    """Add the target and drop rows the model should not learn from or be judged on.

    - duration outside 1-60 minutes
    - trip_distance <= 0 or above MAX_TRIP_DISTANCE (data-entry errors)
    - pickups outside ``month`` (the files contain stray rows from 2008/2009)
    """
    df = df.copy()
    df[config.TARGET] = (df[DROPOFF] - df[PICKUP]).dt.total_seconds() / 60
    keep = df[config.TARGET].between(config.MIN_DURATION, config.MAX_DURATION)
    keep &= df["trip_distance"].gt(0) & df["trip_distance"].le(config.MAX_TRIP_DISTANCE)
    if month is not None:
        start = pd.Timestamp(f"{month}-01")
        keep &= df[PICKUP].ge(start) & df[PICKUP].lt(start + pd.DateOffset(months=1))
    return df.loc[keep].sort_values(PICKUP, kind="stable").reset_index(drop=True)


def load_month(month: str, data_dir: Path | None = None) -> pd.DataFrame:
    return clean(read_raw(month_path(month, data_dir)), month=month)


def next_month(month: str, step: int = 1) -> str:
    return (pd.Period(month, freq="M") + step).strftime("%Y-%m")
