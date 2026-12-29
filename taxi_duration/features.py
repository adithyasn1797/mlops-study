"""Feature engineering, packaged inside the model so serving needs no extra artifact.

The exported model is a scikit-learn Pipeline:
    raw columns -> feature dicts -> DictVectorizer -> regressor
so the vectorizer can never get separated from the model it was fitted with.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from taxi_duration import config


def to_feature_dicts(df) -> list[dict]:
    """Turn rows with PULocationID, DOLocationID, trip_distance into feature dicts."""
    df = pd.DataFrame(df)
    missing = sorted(set(config.MODEL_INPUTS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing model inputs: {missing}")
    pu = pd.to_numeric(df["PULocationID"]).astype("int64").astype(str)
    do = pd.to_numeric(df["DOLocationID"]).astype("int64").astype(str)
    out = pd.DataFrame(
        {
            "PU_DO": pu + "_" + do,
            "trip_distance": pd.to_numeric(df["trip_distance"]).astype(float),
        }
    )
    return out.to_dict(orient="records")


def _int32_indices(X):
    # Some sparse solvers (e.g. Lasso) want 32-bit indices.
    X = X.tocsr()
    X.indices = X.indices.astype(np.int32, copy=False)
    X.indptr = X.indptr.astype(np.int32, copy=False)
    return X


def build_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [
            ("features", FunctionTransformer(to_feature_dicts)),
            ("vectorizer", DictVectorizer()),
            ("int32", FunctionTransformer(_int32_indices, accept_sparse=True)),
            ("model", estimator),
        ]
    )
