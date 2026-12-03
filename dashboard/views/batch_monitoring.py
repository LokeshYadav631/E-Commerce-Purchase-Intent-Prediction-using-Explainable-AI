"""Batch CSV scoring, Potential buyers list, and PSI drift monitoring."""
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.helpers import psi_table, validate_batch_df
from src import config
from src.predict import PurchaseIntentModel


def render_potential_buyers(model: PurchaseIntentModel, scored: pd.DataFrame) -> None:
    st.header("Sessions most likely to convert (held-out test set)")
    lo = st.slider("Minimum purchase probability", 0.0, 1.0, float(round(model.threshold, 2)), 0.01)
    cols = ["proba", "ProductRelated", "ProductRelated_Duration", "PageValues", "ExitRates", "VisitorType", "Month", "TrafficType", config.TARGET]
    sel = scored[scored.proba >= lo].sort_values("proba", ascending=False)
    k = st.columns(3)
    k[0].metric("Sessions flagged", f"{len(sel):,} of {len(scored):,}")
    k[1].metric("Actual buyers among flagged", f"{sel[config.TARGET].mean():.1%}" if len(sel) else "–")
    k[2].metric("Share of all buyers captured", f"{sel[config.TARGET].sum() / max(scored[config.TARGET].sum(), 1):.1%}")
    st.dataframe(sel[cols].round(3), hide_index=True)


def render_batch_and_monitoring(model: PurchaseIntentModel, scored: pd.DataFrame) -> None:
    st.header("Batch CSV scoring & PSI drift monitoring")
    tab_batch, tab_psi = st.tabs(["Batch scoring", "Model monitoring (PSI drift)"])

    bg_path = config.REPORT_DIR / "background_sample.csv"
    ref_df = pd.read_csv(bg_path) if bg_path.exists() else scored[config.RAW_FEATURE_COLS]
    uploaded_df = None

    with tab_batch:
        st.markdown("Upload a CSV containing the 17 raw session columns (`Administrative`, ..., `Weekend`).")
        up = st.file_uploader("Upload session CSV", type=["csv"])
        if up is not None:
            try:
                raw_up = pd.read_csv(up)
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
                return
            ok, missing = validate_batch_df(raw_up)
            if not ok:
                st.error(f"Uploaded CSV is missing required columns: {', '.join(missing)}")
                return
            uploaded_df = raw_up
            th = st.slider("Batch decision threshold", 0.05, 0.95, float(round(model.threshold, 2)), 0.01)
            scored_up = model.predict_batch(raw_up, threshold=th).sort_values("probability", ascending=False)
            c = st.columns(3)
            c[0].metric("Rows scored", f"{len(scored_up):,}")
            c[1].metric("Flagged likely buyers", f"{int(scored_up['will_buy'].sum()):,}")
            c[2].metric("Mean probability", f"{scored_up['probability'].mean():.1%}")
            st.dataframe(scored_up.head(100).round(4), hide_index=True)
            st.download_button(
                "Download scored CSV",
                data=scored_up.to_csv(index=False).encode("utf-8"),
                file_name="scored_sessions.csv",
                mime="text/csv",
            )
        else:
            st.info("No file uploaded yet. You can download a sample template from the held-out test set below:")
            st.download_button(
                "Download sample input CSV (50 rows)",
                data=scored[config.RAW_FEATURE_COLS].head(50).to_csv(index=False).encode("utf-8"),
                file_name="sample_sessions_input.csv",
                mime="text/csv",
            )

    with tab_psi:
        target_source = st.radio(
            "Compare training baseline against:",
            ["Held-out test set", "Uploaded CSV (if provided above)"],
            horizontal=True,
        )
        cur_df = uploaded_df if (target_source.startswith("Uploaded") and uploaded_df is not None) else scored[config.RAW_FEATURE_COLS]
        if target_source.startswith("Uploaded") and uploaded_df is None:
            st.info("Upload a CSV in the Batch scoring tab to check drift on custom data; showing held-out test set PSI.")
        psi_df = psi_table(ref_df, cur_df)
        max_psi = float(psi_df["psi"].max()) if not psi_df.empty else 0.0
        if max_psi >= 0.25:
            st.error(f"Drift warning: maximum PSI is {max_psi:.4f} (>= 0.25 significant shift). Consider retraining.")
        elif max_psi >= 0.10:
            st.warning(f"Moderate distribution shift detected (max PSI = {max_psi:.4f}). Monitor closely.")
        else:
            st.success(f"No feature drift detected (max PSI = {max_psi:.4f} < 0.10).")
        st.plotly_chart(px.bar(psi_df, x="feature", y="psi", color="status", title="Population Stability Index (PSI) vs training baseline"))
        st.dataframe(psi_df, hide_index=True)
