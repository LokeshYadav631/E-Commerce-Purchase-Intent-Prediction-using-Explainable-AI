"""Cached loaders, validation helpers, and PSI drift utilities for the Streamlit dashboard."""

import json
from typing import Tuple

import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.data import clean_data, load_data
from src.predict import PurchaseIntentModel


@st.cache_resource
def get_model() -> PurchaseIntentModel:
    return PurchaseIntentModel()


@st.cache_data
def get_data() -> pd.DataFrame:
    return clean_data(load_data())


@st.cache_data
def get_report(name: str) -> pd.DataFrame:
    return pd.read_csv(config.REPORT_DIR / name)


@st.cache_data
def get_json_report(name: str) -> dict:
    return json.loads((config.REPORT_DIR / name).read_text())


def format_drivers_df(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if "value" in df.columns:
        df["value"] = df["value"].map(lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else str(x))
    return df.round(3)


def validate_batch_df(df: pd.DataFrame) -> Tuple[bool, list[str]]:
    missing = [c for c in config.RAW_FEATURE_COLS if c not in df.columns]
    return len(missing) == 0, missing


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between reference (expected) and target (actual) arrays."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(exp, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_counts, _ = np.histogram(exp, bins=edges)
    a_counts, _ = np.histogram(act, bins=edges)
    e_pct = np.clip(e_counts / max(len(exp), 1), 1e-4, None)
    a_pct = np.clip(a_counts / max(len(act), 1), 1e-4, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def psi_table(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> pd.DataFrame:
    features = ["PageValues", "ProductRelated", "ProductRelated_Duration", "ExitRates", "BounceRates", "Administrative"]
    rows = []
    for f in features:
        if f in ref_df.columns and f in cur_df.columns:
            psi = compute_psi(ref_df[f].values, cur_df[f].values)
            status = (
                "Significant drift (>=0.25)" if psi >= 0.25 else "Moderate shift (0.10-0.25)" if psi >= 0.10 else "Stable (<0.10)"
            )
            rows.append(
                {
                    "feature": f,
                    "ref_mean": round(float(ref_df[f].mean()), 3),
                    "current_mean": round(float(cur_df[f].mean()), 3),
                    "psi": round(psi, 4),
                    "status": status,
                }
            )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


@st.cache_resource
def get_early_model():
    """Early-session pipeline (trained without PageValues) - for comparing scores before checkout telemetry exists."""
    import joblib

    path = config.MODEL_DIR / "early_session_model.joblib"
    return joblib.load(path) if path.exists() else None


@st.cache_data(ttl=30, show_spinner=False)
def api_status(url: str = "http://localhost:8000/health") -> bool:
    """True when the FastAPI service answers /health (checked at most every 30 s)."""
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=0.6) as r:  # noqa: S310 - fixed local URL
            return r.status == 200
    except Exception:  # service not running is a normal state for the dashboard
        return False
