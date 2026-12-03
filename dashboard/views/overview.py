"""Overview page."""
import pandas as pd
import streamlit as st

from dashboard.helpers import get_report
from src import config


def render(df: pd.DataFrame, meta: dict, comp: pd.DataFrame) -> None:
    tm = meta["test_metrics"]["at_profit_threshold"]
    st.title("E-Commerce Purchase Intent Prediction with Explainable AI")
    c = st.columns(6)
    c[0].metric("Sessions analysed", f"{len(df):,}")
    c[1].metric("Conversion rate", f"{df[config.TARGET].mean():.1%}")
    c[2].metric("ROC-AUC (test)", f"{tm['roc_auc']:.3f}")
    c[3].metric("PR-AUC (test)", f"{tm['pr_auc']:.3f}")
    c[4].metric("Recall on buyers", f"{tm['recall']:.1%}")
    c[5].metric("Brier score", f"{tm['brier']:.4f}")

    st.markdown(
        f"Active model: **{meta['best_model']}** (`{meta.get('calibration_method', 'none')}` calibration). "
        "Predicts calibrated purchase probabilities, explains every prediction with SHAP/LIME + counterfactuals, "
        "and lets a growth team optimise intervention profit."
    )
    st.info(
        f"Only {df[config.TARGET].mean():.1%} of sessions convert, so a majority-class dummy is "
        f"{meta['majority_class_accuracy']:.1%} accurate and useless. Judge models on **PR-AUC, recall, and calibrated Brier score**."
    )
    cols = [col for col in ["model", "cv_pr_auc", "cv_pr_auc_std", "cv_roc_auc", "cv_recall", "cv_precision", "cv_f1", "test_pr_auc", "test_brier"] if col in comp.columns]
    st.subheader("Model comparison (5x3 Repeated Stratified CV + Held-out Test)")
    st.dataframe(comp[cols].round(4), hide_index=True)

    early_path = config.REPORT_DIR / "early_session_comparison.csv"
    if early_path.exists():
        st.subheader("Dual-stage deployment: Full vs Early-Session (no PageValues)")
        st.dataframe(get_report("early_session_comparison.csv").round(4), hide_index=True)
