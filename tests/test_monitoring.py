import pandas as pd

from pipelines.monitor_flow import assess, build_report, extract_metrics, to_dataset
from tests.conftest import make_trips


def with_prediction(df):
    df = df.copy()
    df["prediction"] = 3 + 3 * df["trip_distance"]
    return df


def test_no_drift_on_same_distribution():
    ref, cur = with_prediction(make_trips(seed=1)), with_prediction(make_trips(seed=2))
    m = extract_metrics(build_report().run(current_data=to_dataset(cur), reference_data=to_dataset(ref)))
    assert m["row_count"] == len(cur)
    assert m["prediction_drift"] < 0.1
    assert m["share_missing_values"] == 0


def test_drift_detected_on_shifted_distribution():
    ref, cur = with_prediction(make_trips(seed=1)), with_prediction(make_trips(seed=2, shift=8))
    cur.loc[cur.index[:40], "passenger_count"] = float("nan")
    m = extract_metrics(build_report().run(current_data=to_dataset(cur), reference_data=to_dataset(ref)))
    assert m["prediction_drift"] > 0.1
    assert m["num_drifted_columns"] >= 3
    assert m["share_missing_values"] > 0


def test_assess_flags_degradation():
    rows = [{"mae": 6.0, "row_count": 100, "drift_detected": True}] * 3
    verdict = assess(rows, reference_mae=4.0)
    assert verdict["degraded"] and len(verdict["reasons"]) == 2
    healthy = [{"mae": 4.1, "row_count": 100, "drift_detected": False}] * 3
    assert not assess(healthy, reference_mae=4.0)["degraded"]
