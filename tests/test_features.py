import pandas as pd
import pytest

from taxi_duration.data import clean, next_month
from taxi_duration.features import to_feature_dicts


def test_feature_dicts():
    df = pd.DataFrame({"PULocationID": [10, 20], "DOLocationID": [30, 40], "trip_distance": [1.5, 2]})
    assert to_feature_dicts(df) == [
        {"PU_DO": "10_30", "trip_distance": 1.5},
        {"PU_DO": "20_40", "trip_distance": 2.0},
    ]


def test_feature_dicts_accepts_records():
    assert to_feature_dicts([{"PULocationID": 1, "DOLocationID": 2, "trip_distance": 3}]) == [
        {"PU_DO": "1_2", "trip_distance": 3.0}
    ]


def test_feature_dicts_missing_column():
    with pytest.raises(ValueError, match="trip_distance"):
        to_feature_dicts(pd.DataFrame({"PULocationID": [1], "DOLocationID": [2]}))


def test_clean_drops_bad_rows(trips):
    bad = trips.head(3).copy()
    bad.loc[bad.index[0], "trip_distance"] = 86_000           # data-entry error
    bad.loc[bad.index[1], "lpep_pickup_datetime"] = pd.Timestamp("2009-01-01")  # wrong month
    bad.loc[bad.index[2], "lpep_dropoff_datetime"] = bad.loc[bad.index[2], "lpep_pickup_datetime"]  # 0 min
    out = clean(pd.concat([trips, bad]), month="2026-03")
    assert len(out) == len(trips)
    assert out["trip_distance"].max() <= 100
    assert out["duration"].between(1, 60).all()


def test_next_month():
    assert next_month("2026-12") == "2027-01"
    assert next_month("2026-03", -1) == "2026-02"
