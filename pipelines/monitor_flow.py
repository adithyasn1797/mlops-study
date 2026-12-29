"""Batch monitoring pipeline (Prefect flow).

Replays a month of trips one day at a time, as if each day were a production
batch scored by the exported model. For every day it computes, against the
reference data saved by the training flow:

- prediction drift (Evidently ValueDrift on the prediction column)
- number / share of drifted input columns (Evidently DriftedColumnsCount)
- share of rows with at least one missing value (Evidently DatasetMissingValueCount)
- MAE / RMSE against the actual durations (available for historical data)

Results are upserted into Postgres table ``monitoring_metrics`` (Grafana reads
it) and an Evidently HTML report for the whole month goes to reports/.
If the month looks degraded, it can trigger the training flow (--retrain-on-drift).

Run:  python -m pipelines.monitor_flow --month 2026-03
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
import psycopg
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import DatasetMissingValueCount, DriftedColumnsCount, RowCount, ValueDrift
from prefect import flow, get_run_logger, task
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from taxi_duration import config
from taxi_duration.data import PICKUP, load_month, next_month

MONITOR_COLUMNS = config.MONITOR_NUMERICAL + config.MONITOR_CATEGORICAL + ["prediction"]

# A day is flagged when either drift signal crosses its threshold.
PREDICTION_DRIFT_THRESHOLD = 0.1  # Evidently's default for normed Wasserstein distance
DRIFTED_SHARE_THRESHOLD = 0.5
# The month is "degraded" (retraining trigger) when either of these holds.
MAX_DRIFTED_DAYS_SHARE = 0.5
MAX_MAE_INCREASE = 0.20  # 20% worse than on the reference data

# Zone columns have ~230-250 values, too many for a ~1,300-trip day: even a
# random sample of the reference itself scores ~0.15 Jensen-Shannon distance,
# so every day looked drifted. Comparing the busiest zones plus one "other"
# bucket brings that noise floor down to ~0.06, below the 0.1 threshold.
TOP_ZONES = 20
OTHER_ZONE = "other"

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS monitoring_metrics (
    batch_date            timestamp NOT NULL,
    model_version         text      NOT NULL,
    row_count             integer,
    prediction_drift      double precision,
    num_drifted_columns   integer,
    share_drifted_columns double precision,
    share_rows_with_missing double precision,
    mae                   double precision,
    rmse                  double precision,
    drift_detected        boolean,
    created_at            timestamptz DEFAULT now(),
    PRIMARY KEY (batch_date, model_version)
)
"""

UPSERT = """
INSERT INTO monitoring_metrics (batch_date, model_version, row_count, prediction_drift,
    num_drifted_columns, share_drifted_columns, share_rows_with_missing, mae, rmse, drift_detected)
VALUES (%(batch_date)s, %(model_version)s, %(row_count)s, %(prediction_drift)s,
    %(num_drifted_columns)s, %(share_drifted_columns)s, %(share_rows_with_missing)s,
    %(mae)s, %(rmse)s, %(drift_detected)s)
ON CONFLICT (batch_date, model_version) DO UPDATE SET
    row_count = EXCLUDED.row_count, prediction_drift = EXCLUDED.prediction_drift,
    num_drifted_columns = EXCLUDED.num_drifted_columns,
    share_drifted_columns = EXCLUDED.share_drifted_columns,
    share_rows_with_missing = EXCLUDED.share_rows_with_missing,
    mae = EXCLUDED.mae, rmse = EXCLUDED.rmse,
    drift_detected = EXCLUDED.drift_detected, created_at = now()
"""

DATA_DEFINITION = DataDefinition(
    numerical_columns=config.MONITOR_NUMERICAL + ["prediction"],
    categorical_columns=config.MONITOR_CATEGORICAL,
)


def top_zones(reference: pd.DataFrame, n: int = TOP_ZONES) -> dict[str, list[str]]:
    """The n most common values of each zone column in the reference data."""
    return {
        col: reference[col].astype("Int64").astype(str).value_counts().index[:n].tolist()
        for col in config.MONITOR_CATEGORICAL
    }


def to_dataset(df: pd.DataFrame, zones: dict[str, list[str]] | None = None) -> Dataset:
    """Evidently dataset; with ``zones``, any zone not listed becomes OTHER_ZONE."""
    frame = df[MONITOR_COLUMNS].copy()
    for col in config.MONITOR_CATEGORICAL:
        frame[col] = frame[col].astype("Int64").astype(str)
        if zones is not None:
            frame[col] = frame[col].where(frame[col].isin(zones[col]), OTHER_ZONE)
    return Dataset.from_pandas(frame, data_definition=DATA_DEFINITION)


def build_report() -> Report:
    # Drift methods are pinned: by default Evidently picks a method by sample size
    # (a K-S p-value under 1000 rows, where *low* means drift), so scores from
    # small and large days would not be comparable on one chart.
    return Report(
        [
            RowCount(),
            ValueDrift(column="prediction", method="wasserstein", threshold=PREDICTION_DRIFT_THRESHOLD),
            DriftedColumnsCount(
                columns=MONITOR_COLUMNS,
                drift_share=DRIFTED_SHARE_THRESHOLD,
                num_method="wasserstein",
                cat_method="jensenshannon",
            ),
            DatasetMissingValueCount(columns=MONITOR_COLUMNS),
        ]
    )


def extract_metrics(snapshot) -> dict:
    """Pull the numbers out of an Evidently 0.7 snapshot by metric type."""
    values = {m["config"]["type"].rsplit(":", 1)[-1]: m["value"] for m in snapshot.dict()["metrics"]}
    return {
        "row_count": int(values["RowCount"]),
        "prediction_drift": float(values["ValueDrift"]),
        "num_drifted_columns": int(values["DriftedColumnsCount"]["count"]),
        "share_drifted_columns": float(values["DriftedColumnsCount"]["share"]),
        "share_rows_with_missing": float(values["DatasetMissingValueCount"]["share"]),
    }


def with_database(url: str) -> tuple[str, str]:
    """Split a postgres URL into (server URL on the 'postgres' db, target db name)."""
    base, dbname = url.rsplit("/", 1)
    return f"{base}/postgres", dbname


@task(retries=3, retry_delay_seconds=5)
def prepare_database(url: str = config.MONITORING_DB_URL) -> None:
    server_url, dbname = with_database(url)
    with psycopg.connect(server_url, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,)).fetchone()
        if not exists:
            conn.execute(f'CREATE DATABASE "{dbname}"')
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(CREATE_TABLE)
        # Older tables called this column share_missing_values; it always held
        # the share of rows (not cells) with a missing value.
        renamed = conn.execute(
            "SELECT 1 FROM information_schema.columns"
            " WHERE table_name = 'monitoring_metrics' AND column_name = 'share_missing_values'"
        ).fetchone()
        if renamed:
            conn.execute(
                "ALTER TABLE monitoring_metrics RENAME COLUMN share_missing_values TO share_rows_with_missing"
            )


@task
def load_model_and_reference():
    if not config.MODEL_PATH.exists() or not config.REFERENCE_PATH.exists():
        raise FileNotFoundError("No exported model/reference. Run: python -m pipelines.train_flow")
    model = joblib.load(config.MODEL_PATH)
    meta = json.loads(config.MODEL_META_PATH.read_text())
    reference = pd.read_parquet(config.REFERENCE_PATH)
    return model, meta, reference


@task
def score_month(month: str, model) -> pd.DataFrame:
    df = load_month(month)
    df["prediction"] = model.predict(df[config.MODEL_INPUTS])
    df["batch_date"] = df[PICKUP].dt.normalize()
    get_run_logger().info("Scored %s: %d rows over %d days", month, len(df), df["batch_date"].nunique())
    return df


@task
def monitor_day(
    day: pd.Timestamp,
    batch: pd.DataFrame,
    reference: pd.DataFrame,
    model_version: str,
    zones: dict[str, list[str]],
) -> dict:
    snapshot = build_report().run(
        current_data=to_dataset(batch, zones), reference_data=to_dataset(reference, zones)
    )
    row = {
        "batch_date": day.to_pydatetime(),
        "model_version": model_version,
        **extract_metrics(snapshot),
        "mae": float(mean_absolute_error(batch[config.TARGET], batch["prediction"])),
        "rmse": float(root_mean_squared_error(batch[config.TARGET], batch["prediction"])),
    }
    row["drift_detected"] = bool(
        row["prediction_drift"] > PREDICTION_DRIFT_THRESHOLD
        or row["share_drifted_columns"] >= DRIFTED_SHARE_THRESHOLD
    )
    return row


@task(retries=3, retry_delay_seconds=5)
def write_metrics(rows: list[dict], url: str = config.MONITORING_DB_URL) -> None:
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        cur.executemany(UPSERT, rows)
    get_run_logger().info("Wrote %d rows to monitoring_metrics", len(rows))


@task
def save_month_report(
    month: str, current: pd.DataFrame, reference: pd.DataFrame, zones: dict[str, list[str]]
) -> str:
    out_dir = config.REPORTS_DIR / "monitoring"
    out_dir.mkdir(parents=True, exist_ok=True)
    snapshot = build_report().run(
        current_data=to_dataset(current, zones), reference_data=to_dataset(reference, zones)
    )
    path = out_dir / f"drift_{month}.html"
    snapshot.save_html(str(path))
    return str(path)


def assess(rows: list[dict], reference_mae: float) -> dict:
    month_mae = float(np.average([r["mae"] for r in rows], weights=[r["row_count"] for r in rows]))
    drifted_days_share = sum(r["drift_detected"] for r in rows) / len(rows)
    reasons = []
    if drifted_days_share >= MAX_DRIFTED_DAYS_SHARE:
        reasons.append(f"drift on {drifted_days_share:.0%} of days")
    if month_mae > reference_mae * (1 + MAX_MAE_INCREASE):
        reasons.append(f"MAE {month_mae:.2f} vs reference {reference_mae:.2f}")
    return {
        "month_mae": month_mae,
        "reference_mae": reference_mae,
        "drifted_days_share": drifted_days_share,
        "degraded": bool(reasons),
        "reasons": reasons,
    }


@flow(name="monitor-taxi-duration")
def monitor_flow(month: str = "2026-03", retrain_on_drift: bool = False) -> dict:
    logger = get_run_logger()
    prepare_database()
    model, meta, reference = load_model_and_reference()
    scored = score_month(month, model)
    zones = top_zones(reference)

    rows = [
        monitor_day(day, batch, reference, meta["version"], zones)
        for day, batch in scored.groupby("batch_date")
    ]
    write_metrics(rows)
    report_path = save_month_report(month, scored, reference, zones)

    verdict = assess(rows, meta["reference_mae"])
    logger.info("Month %s: %s", month, verdict)
    result = {
        "month": month,
        "model_version": meta["version"],
        "days": len(rows),
        "report": report_path,
        **verdict,
    }

    if verdict["degraded"]:
        logger.warning(
            "ALERT: model v%s degraded on %s (%s)", meta["version"], month, "; ".join(verdict["reasons"])
        )
        if retrain_on_drift:
            from pipelines.train_flow import train_flow

            # Retrain on the month before, validate on the month that degraded.
            result["retraining"] = train_flow(train_month=next_month(month, -1), val_month=month)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--month", nargs="+", default=["2026-03"], help="one or more YYYY-MM months")
    parser.add_argument("--retrain-on-drift", action="store_true")
    args = parser.parse_args()
    for m in args.month:
        print(json.dumps(monitor_flow(m, args.retrain_on_drift), indent=2, default=str))
