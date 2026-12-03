"""Explainability page: SHAP global/dependence/interaction, TP/TN/FP/FN local, LIME agreement, Model card."""
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.helpers import format_drivers_df, get_json_report, get_report
from src import config


def render() -> None:
    st.header("What drives purchase intent?")
    perm = get_report("permutation_importance.csv").head(12).iloc[::-1]
    st.plotly_chart(px.bar(perm, x="importance", y="feature", orientation="h", error_x="std",
                           title="Permutation importance (drop in PR-AUC when shuffled)"))

    c1, c2 = st.columns(2)
    if (config.FIG_DIR / "xai_01_shap_beeswarm.png").exists():
        c1.image(str(config.FIG_DIR / "xai_01_shap_beeswarm.png"), caption="SHAP summary (beeswarm)")
    if (config.FIG_DIR / "xai_02_shap_bar.png").exists():
        c2.image(str(config.FIG_DIR / "xai_02_shap_bar.png"), caption="SHAP mean |value|")

    c3, c4 = st.columns(2)
    if (config.FIG_DIR / "xai_05_shap_dependence_top5.png").exists():
        c3.image(str(config.FIG_DIR / "xai_05_shap_dependence_top5.png"), caption="Top-5 SHAP dependence plots")
    if (config.FIG_DIR / "xai_06_shap_interaction_top_pair.png").exists():
        c4.image(str(config.FIG_DIR / "xai_06_shap_interaction_top_pair.png"), caption="Top-pair SHAP interaction values")

    ex = get_json_report("sample_local_explanations.json")
    st.subheader("Worked local examples (TP, TN, FP, FN)")
    case_keys = [k for k in ("tp", "tn", "fp", "fn") if k in ex] or list(ex.keys())
    tabs = st.tabs([k.upper().replace("_", " ") for k in case_keys])
    for tab, k in zip(tabs, case_keys):
        v = ex[k]
        with tab:
            st.write(f"Predicted probability **{v['probability']:.1%}** · actual outcome: **{'purchase' if v['actual'] else 'no purchase'}**")
            if "summary" in v:
                st.info(v["summary"])
            st.dataframe(format_drivers_df(v["top_drivers"]), hide_index=True)

    cons_path = config.REPORT_DIR / "xai_consistency_and_lime.json"
    if cons_path.exists():
        cons = get_json_report("xai_consistency_and_lime.json")
        st.subheader("SHAP vs LIME & Permutation consistency")
        m1, m2 = st.columns(2)
        m1.metric("SHAP vs Permutation Spearman rho", f"{cons.get('shap_vs_permutation_spearman', 0):.3f}")
        m2.metric("LIME top-5 Jaccard stability (5 seeds)", f"{cons.get('lime_stability_top5_jaccard_mean', 0):.3f}")
        if cons.get("lime_vs_shap_local"):
            st.dataframe(pd.DataFrame(cons["lime_vs_shap_local"]), hide_index=True)

    with st.expander("Model card & Responsible Use"):
        mc_path = config.ROOT / "MODEL_CARD.md"
        if mc_path.exists():
            st.markdown(mc_path.read_text())
        else:
            st.markdown(
                "**Intended use:** rank live sessions by calibrated purchase likelihood for low-cost interventions.  \n"
                "**Not for:** individual pricing, credit/eligibility, or tying scores to personal identity."
            )
