"""Training pipeline (Prefect flow).

1. load the training and validation months
2. train each candidate model, logging params/metrics/model to MLflow
3. register the best candidate in the MLflow model registry
4. promote it to the ``production`` alias only if it beats the current
   production model on the same validation data
5. export the production model + reference data for serving and monitoring

Run:  python -m pipelines.train_flow --train-month 2026-01 --val-month 2026-02
"""

import argparse
import json
from datetime import UTC, datetime

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
import xgboost
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from prefect import flow, get_run_logger, task
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

from taxi_duration import config
from taxi_duration.data import load_month
from taxi_duration.features import build_pipeline

CANDIDATES = {
    "linear_regression": lambda: LinearRegression(),
    "xgboost": lambda: XGBRegressor(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.08,
        min_child_weight=2,
        subsample=0.9,
        colsample_bytree=0.9,
        n_jobs=-1,
        random_state=42,
    ),
}

# Our feature functions and XGBoost classes, which MLflow's skops serializer must be told to trust.
TRUSTED_TYPES = [
    "taxi_duration.features.to_feature_dicts",
    "taxi_duration.features._int32_indices",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBRegressor",
]

# A pickled model is only supported by the library versions it was saved with.
# When these change (e.g. after `uv lock --upgrade`), a retrained model replaces
# production if it is within this fraction of production's RMSE.
LIBRARY_CHANGE_TOLERANCE = 0.01


def library_versions() -> dict[str, str]:
    return {"sklearn_version": sklearn.__version__, "xgboost_version": xgboost.__version__}


def setup_mlflow() -> MlflowClient:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_registry_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    return MlflowClient()


def evaluate(model, df: pd.DataFrame) -> dict:
    preds = model.predict(df[config.MODEL_INPUTS])
    return {
        "rmse": float(root_mean_squared_error(df[config.TARGET], preds)),
        "mae": float(mean_absolute_error(df[config.TARGET], preds)),
    }


@task(retries=1)
def load_data(month: str) -> pd.DataFrame:
    df = load_month(month)
    get_run_logger().info("Loaded %s: %d rows", month, len(df))
    return df


@task
def train_candidate(
    name: str, df_train: pd.DataFrame, df_val: pd.DataFrame, train_month: str, val_month: str
) -> dict:
    logger = get_run_logger()
    estimator = CANDIDATES[name]()
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags(
            {"model": name, "pipeline": "train_flow", "metric_definition": "rmse_v3", **library_versions()}
        )
        mlflow.log_params(
            {
                "train_month": train_month,
                "val_month": val_month,
                "train_rows": len(df_train),
                "val_rows": len(df_val),
                "max_trip_distance": config.MAX_TRIP_DISTANCE,
            }
        )
        mlflow.log_params(
            {f"model__{k}": v for k, v in estimator.get_params().items() if v is not None and not callable(v)}
        )

        pipeline = build_pipeline(estimator)
        pipeline.fit(df_train[config.MODEL_INPUTS], df_train[config.TARGET])
        metrics = evaluate(pipeline, df_val)
        mlflow.log_metrics(metrics)

        sample = df_val[config.MODEL_INPUTS].head(5)
        info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=infer_signature(sample, pipeline.predict(sample)),
            input_example=sample,
            code_paths=[str(config.ROOT / "taxi_duration")],
            skops_trusted_types=TRUSTED_TYPES,
        )
    logger.info("%s: val RMSE %.3f, MAE %.3f", name, metrics["rmse"], metrics["mae"])
    return {"name": name, "run_id": run.info.run_id, "model_uri": info.model_uri, **metrics}


def decide_promotion(new_rmse: float, current_rmse: float, same_libraries: bool) -> tuple[bool, str]:
    """Should a new model replace production? Returns (promote, reason)."""
    if new_rmse < current_rmse:
        return True, f"RMSE {new_rmse:.3f} < {current_rmse:.3f}"
    if not same_libraries and new_rmse <= current_rmse * (1 + LIBRARY_CHANGE_TOLERANCE):
        return True, (
            f"trained with other library versions; new RMSE {new_rmse:.3f} "
            f"is within {LIBRARY_CHANGE_TOLERANCE:.0%} of {current_rmse:.3f}"
        )
    return False, f"RMSE {current_rmse:.3f} <= new {new_rmse:.3f}"


@task
def register_and_promote(best: dict, df_val: pd.DataFrame, client: MlflowClient) -> dict:
    """Register the best run; move the production alias only if it should replace production."""
    logger = get_run_logger()
    version = mlflow.register_model(best["model_uri"], config.MODEL_NAME)
    client.set_model_version_tag(config.MODEL_NAME, version.version, "val_rmse", f"{best['rmse']:.4f}")

    try:
        current = client.get_model_version_by_alias(config.MODEL_NAME, config.PRODUCTION_ALIAS)
    except MlflowException:
        current = None

    if current is None:
        promoted, reason = True, "no production model yet"
    else:
        current_model = mlflow.sklearn.load_model(f"models:/{config.MODEL_NAME}/{current.version}")
        current_rmse = evaluate(current_model, df_val)["rmse"]
        current_tags = client.get_run(current.run_id).data.tags
        same_libraries = all(current_tags.get(k) == v for k, v in library_versions().items())
        promoted, reason = decide_promotion(best["rmse"], current_rmse, same_libraries)
        reason = f"v{current.version}: {reason}"

    if promoted:
        client.set_registered_model_alias(config.MODEL_NAME, config.PRODUCTION_ALIAS, version.version)
        logger.info("Promoted version %s to @%s (%s)", version.version, config.PRODUCTION_ALIAS, reason)
    else:
        logger.info("Kept version %s as @%s (%s)", current.version, config.PRODUCTION_ALIAS, reason)
    return {
        "registered_version": version.version,
        "promoted": promoted,
        "reason": reason,
        "production_version": version.version if promoted else current.version,
    }


@task
def export_production(df_val: pd.DataFrame, client: MlflowClient) -> dict:
    """Write models/model.pkl (for the Docker service) and the monitoring reference."""
    version = client.get_model_version_by_alias(config.MODEL_NAME, config.PRODUCTION_ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{config.MODEL_NAME}/{version.version}")

    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)

    reference = df_val.copy()
    reference["prediction"] = model.predict(reference[config.MODEL_INPUTS])
    reference.to_parquet(config.REFERENCE_PATH, index=False)

    meta = {
        "model_name": config.MODEL_NAME,
        "version": str(version.version),
        "run_id": version.run_id,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "reference_rows": len(reference),
        **{f"reference_{k}": v for k, v in evaluate(model, reference).items()},
    }
    config.MODEL_META_PATH.write_text(json.dumps(meta, indent=2))
    get_run_logger().info("Exported version %s to %s", version.version, config.MODEL_PATH)
    return meta


@flow(name="train-taxi-duration")
def train_flow(
    train_month: str = "2026-01", val_month: str = "2026-02", candidates: tuple[str, ...] = tuple(CANDIDATES)
) -> dict:
    client = setup_mlflow()
    df_train = load_data(train_month)
    df_val = load_data(val_month)

    results = [train_candidate(name, df_train, df_val, train_month, val_month) for name in candidates]
    best = min(results, key=lambda r: r["rmse"])
    get_run_logger().info("Best candidate: %s (RMSE %.3f)", best["name"], best["rmse"])

    decision = register_and_promote(best, df_val, client)
    meta = export_production(df_val, client)
    return {"best": best, **decision, "exported": meta}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train-month", default="2026-01")
    parser.add_argument("--val-month", default="2026-02")
    parser.add_argument("--candidates", nargs="+", choices=list(CANDIDATES), default=list(CANDIDATES))
    args = parser.parse_args()
    print(
        json.dumps(
            train_flow(args.train_month, args.val_month, tuple(args.candidates)), indent=2, default=str
        )
    )
