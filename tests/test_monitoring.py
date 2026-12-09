import numpy as np
from evidently import Report
from evidently.metrics import ValueDrift

from pipelines.monitor_flow import OTHER_ZONE, assess, build_report, extract_metrics, to_dataset, top_zones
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
    assert m["share_rows_with_missing"] == 0


def test_drift_detected_on_shifted_distribution():
    ref, cur = with_prediction(make_trips(seed=1)), with_prediction(make_trips(seed=2, shift=8))
    cur.loc[cur.index[:40], "passenger_count"] = float("nan")
    m = extract_metrics(build_report().run(current_data=to_dataset(cur), reference_data=to_dataset(ref)))
    assert m["prediction_drift"] > 0.1
    assert m["num_drifted_columns"] >= 3
    assert m["share_rows_with_missing"] > 0


def test_assess_flags_degradation():
    rows = [{"mae": 6.0, "row_count": 100, "drift_detected": True}] * 3
    verdict = assess(rows, reference_mae=4.0)
    assert verdict["degraded"] and len(verdict["reasons"]) == 2
    healthy = [{"mae": 4.1, "row_count": 100, "drift_detected": False}] * 3
    assert not assess(healthy, reference_mae=4.0)["degraded"]


def zone_trips(n, seed, zone_weights=None):
    """Trips over 240 zones, like the real data (many zones, few trips each)."""
    rng = np.random.default_rng(seed)
    df = make_trips(n=n, seed=seed)
    zone_ids = np.arange(1, 241)
    p = zone_weights if zone_weights is not None else 1 / zone_ids  # a few busy zones, long tail
    p = p / p.sum()
    df["PULocationID"] = rng.choice(zone_ids, n, p=p)
    df["DOLocationID"] = rng.choice(zone_ids, n, p=p)
    return with_prediction(df)


def drifted_zone_columns(ref, cur, zones):
    snapshot = Report([ValueDrift(column=c, method="jensenshannon") for c in ("PULocationID", "DOLocationID")]
                      ).run(current_data=to_dataset(cur, zones), reference_data=to_dataset(ref, zones))
    return [m["value"] for m in snapshot.dict()["metrics"]]


def test_zone_grouping_removes_sampling_noise():
    ref, day = zone_trips(30_000, seed=1), zone_trips(1_300, seed=2)  # same distribution
    assert all(v > 0.1 for v in drifted_zone_columns(ref, day, zones=None))  # the old false alarm
    assert all(v < 0.1 for v in drifted_zone_columns(ref, day, zones=top_zones(ref)))


def test_zone_grouping_still_detects_real_shift():
    ref = zone_trips(30_000, seed=1)
    shifted = zone_trips(1_300, seed=2, zone_weights=1 / np.arange(240, 0, -1))  # busy zones go quiet
    assert all(v > 0.1 for v in drifted_zone_columns(ref, shifted, zones=top_zones(ref)))


def test_top_zones_maps_rest_to_other():
    ref = zone_trips(5_000, seed=1)
    zones = top_zones(ref, n=5)
    frame = to_dataset(ref, zones).as_dataframe()
    assert frame["PULocationID"].nunique() == 6
    assert (frame["PULocationID"] == OTHER_ZONE).any()
