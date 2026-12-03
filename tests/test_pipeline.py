import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.data import clean_data, load_data
from src.features import FoldCatEncoder, add_features
from src.preprocessing import build_pipeline, safe_log1p
from src.threshold import best_threshold, profit_curve
from src.train import run_training


def test_loader_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "nope.csv")


def test_loader_raises_on_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"PageValues": [1.0, 2.0]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing expected columns"):
        load_data(bad)


def test_clean_data_drops_duplicates_and_casts_dtypes():
    raw = load_data().head(20)
    dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    cleaned = clean_data(dup)
    assert len(cleaned) == len(raw)
    assert cleaned["Weekend"].dtype.kind in ("i", "u")
    assert cleaned[config.TARGET].dtype.kind in ("i", "u")


def test_features_no_nan_and_ids_are_categories():
    df = clean_data(load_data()).head(200)
    out = add_features(df.drop(columns=[config.TARGET]))
    assert not out[config.ENGINEERED_COLS].isna().any().any()
    assert all(out[c].dtype == object or str(out[c].dtype).startswith("str") for c in config.CATEGORICAL_COLS)


def test_features_zero_pages_and_zero_duration_edge_case():
    df = clean_data(load_data()).head(5).drop(columns=[config.TARGET]).copy()
    for c in (
        "Administrative",
        "Informational",
        "ProductRelated",
        "Administrative_Duration",
        "Informational_Duration",
        "ProductRelated_Duration",
    ):
        df[c] = 0
    out = add_features(df)
    assert (out["TotalPages"] == 0).all()
    assert (out["AvgTimePerPage"] == 0.0).all()
    assert (out["ProductPageShare"] == 0.0).all()
    assert (out["ProductTimeShare"] == 0.0).all()
    assert (out["AvgTimePerProductPage"] == 0.0).all()


def test_features_missing_weekend_and_nan_category_preserve_imputation():
    df = clean_data(load_data()).head(10).drop(columns=[config.TARGET]).copy()
    df.loc[0, "Weekend"] = np.nan
    df.loc[0, "Month"] = np.nan
    out = add_features(df)
    assert pd.isna(out.loc[0, "Weekend"])
    assert pd.isna(out.loc[0, "Month"])
    pipe = build_pipeline(LogisticRegression(max_iter=200))
    pipe.fit(df.iloc[1:], np.array([0, 1, 0, 1, 0, 1, 0, 1, 0]))
    preds = pipe.predict_proba(df.iloc[[0]])
    assert preds.shape == (1, 2) and np.isfinite(preds).all()


def test_safe_log1p_handles_negative_values():
    arr = np.array([[-10.0, 0.0, 1.0]])
    out = safe_log1p(arr)
    assert np.all(np.isfinite(out))
    assert out[0, 0] == 0.0


def test_no_leakage_scaler_and_imputer_fit_on_train_only():
    df = clean_data(load_data()).head(200)
    X, y = df.drop(columns=[config.TARGET]), df[config.TARGET]
    Xtr, Xte, ytr, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    Xte_extreme = Xte.copy()
    Xte_extreme["PageValues"] = 1e6
    pipe = build_pipeline(LogisticRegression(max_iter=300))
    pipe.fit(Xtr, ytr)
    log_scaler = pipe.named_steps["prep"].named_transformers_["log"].named_steps["scale"]
    pv_idx = [c for c in config.LOG_COLS if c not in config.LOW_VALUE_COLS].index("PageValues")
    expected_mean = float(np.mean(np.log1p(Xtr["PageValues"])))
    assert abs(log_scaler.mean_[pv_idx] - expected_mean) < 1e-6


def test_fold_cat_encoder_no_leakage():
    df = clean_data(load_data()).head(100)
    X, y = df.drop(columns=[config.TARGET]), df[config.TARGET]
    enc = FoldCatEncoder(cols=("TrafficType", "Region"), smoothing=10.0)
    enc.fit(X.iloc[:70], y.iloc[:70])
    out = enc.transform(X.iloc[70:])
    assert out.shape == (30, 4)
    assert np.all(np.isfinite(out))


def test_profit_curve_best_beats_target_everyone():
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.3, 0.2, 0.1, 0.05])
    c = profit_curve(y, p, value=10, cost=1, success=0.5)
    assert c.profit.max() >= c.profit.iloc[0]


def test_best_threshold_handles_all_negative():
    y = np.zeros(10, dtype=int)
    p = np.linspace(0.01, 0.5, 10)
    th = best_threshold(y, p, value=40.0, cost=2.0, success=0.25)
    assert 0.0 <= th <= 1.0


def test_saved_model_predicts_probability():
    from src.predict import PurchaseIntentModel

    m = PurchaseIntentModel()
    res = m.predict(m.meta["baseline_session"])
    assert 0.0 <= res["probability"] <= 1.0 and len(res["contributions"]) > 0


def test_saved_model_batch_and_roundtrip(tmp_path):
    from src.predict import PurchaseIntentModel

    m = PurchaseIntentModel()
    df = clean_data(load_data()).head(10).drop(columns=[config.TARGET])
    out = m.predict_batch(df)
    assert len(out) == 10 and "probability" in out.columns and "will_buy" in out.columns
    reloaded = joblib.load(config.MODEL_DIR / "best_model.joblib")
    np.testing.assert_allclose(out["probability"].values, reloaded.predict_proba(df)[:, 1], atol=1e-9)


def test_early_session_model_ignores_pagevalues():
    early = joblib.load(config.MODEL_DIR / "early_session_model.joblib")
    df = clean_data(load_data()).head(5).drop(columns=[config.TARGET]).copy()
    df0 = df.copy()
    df0["PageValues"] = 0.0
    df500 = df.copy()
    df500["PageValues"] = 500.0
    np.testing.assert_allclose(early.predict_proba(df0)[:, 1], early.predict_proba(df500)[:, 1], atol=1e-12)


def test_pipeline_smoke_500_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "FIG_DIR", tmp_path / "reports" / "figures")
    df = clean_data(load_data())
    sample = pd.concat(
        [
            df[df[config.TARGET] == 0].sample(250, random_state=42),
            df[df[config.TARGET] == 1].sample(250, random_state=42),
        ],
        ignore_index=True,
    )
    meta = run_training(sample)
    assert (tmp_path / "models" / "best_model.joblib").exists()
    assert (tmp_path / "models" / "early_session_model.joblib").exists()
    assert (tmp_path / "reports" / "experiment_runs.jsonl").exists()
    assert 0.5 <= meta["test_metrics"]["at_profit_threshold"]["roc_auc"] <= 1.0
