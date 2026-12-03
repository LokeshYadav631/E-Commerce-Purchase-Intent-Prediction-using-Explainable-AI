"""Step 2 - leak-free preprocessing + model Pipeline (fit per CV fold automatically)."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config
from src.features import add_features


def safe_log1p(X):
    """Clip negative inputs before log1p so extreme values never yield NaNs."""
    return np.log1p(np.clip(np.asarray(X, dtype=float), 0.0, None))


def build_preprocessor(drop: tuple = config.LOW_VALUE_COLS) -> ColumnTransformer:
    log_cols = [c for c in config.LOG_COLS if c not in drop]
    plain = [c for c in config.PLAIN_NUMERIC_COLS if c not in drop]
    cats = [c for c in config.CATEGORICAL_COLS if c not in drop]
    transformers = []
    if log_cols:
        log_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(safe_log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]
        )
        transformers.append(("log", log_pipe, log_cols))
    if plain:
        num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        transformers.append(("num", num_pipe, plain))
    if cats:
        cat_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cats))
    return ColumnTransformer(transformers, sparse_threshold=0, verbose_feature_names_out=False)


def build_pipeline(model, drop: tuple = config.LOW_VALUE_COLS) -> Pipeline:
    """features -> preprocessing -> classifier. One object = no train/serve skew."""
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features, validate=False)),
            ("prep", build_preprocessor(drop)),
            ("clf", model),
        ]
    )
